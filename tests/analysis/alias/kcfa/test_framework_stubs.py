"""Tests for declarative framework model specs, stub generation, and k-CFA integration."""

from __future__ import annotations

import json
from pathlib import Path

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.stubs.generator import (
    DEFAULT_CONFIG_ROOT,
    check_framework_stubs_up_to_date,
    compile_native_effects,
    extract_alias_spec_from_package,
    generate_framework_stubs,
    synthesize_framework_modules,
)


def _points(result, name: str) -> set[str]:
    return result.points_to_name_union(name)


def test_generated_framework_stubs_are_up_to_date_with_configs() -> None:
    assert check_framework_stubs_up_to_date()


def test_generator_harvests_sibling_configs_without_corrupting_api_shapes() -> None:
    modules = synthesize_framework_modules()
    assert "boto3" in modules
    assert "client" in modules["boto3"].functions
    assert "boto3.client.s3" not in modules
    assert "_HTTPMove" in modules["aiohttp.web_exceptions"].classes

    effects = compile_native_effects()
    paths = {entry["access_path"]: entry for entry in effects}
    assert paths["typing_extensions.cast"]["exhaustive"] is True
    # Derived from taint config propagations cleanly as non-exhaustive flow rules.
    assert "json.loads" in paths
    assert paths["json.loads"].get("exhaustive", False) is False


def test_custom_framework_spec_generation_and_loading(tmp_path: Path) -> None:
    cfg_root = tmp_path / "config"
    (cfg_root / "alias").mkdir(parents=True)
    (cfg_root / "alias" / "custompkg.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "framework": "custompkg",
                "version": "1.0",
                "modules": {
                    "custompkg": {
                        "functions": {
                            "identity_wrap": {
                                "params": "val",
                                "behavior": "return_arg",
                                "arg_index": 0,
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    stub_dir = tmp_path / "stubs"
    manifest = generate_framework_stubs(
        stub_dir, config_root=cfg_root, include_sibling_configs=False
    )
    assert manifest["module_count"] == 1

    entry = tmp_path / "app.py"
    entry.write_text(
        "from custompkg import identity_wrap\n"
        "class Marker: pass\n"
        "m = Marker()\n"
        "out = identity_wrap(m)\n",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        framework_stub_paths=[stub_dir],
    ).run()
    assert result.complete
    assert _points(result, "m") <= _points(result, "out")


def test_workspace_module_takes_precedence_over_framework_stub(tmp_path: Path) -> None:
    pkg = tmp_path / "requests"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "class LocalSentinel: pass\n" "def custom_local():\n" "    return LocalSentinel()\n",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.py"
    entry.write_text(
        "import requests\n" "out = requests.custom_local()\n",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(entry, project_path=tmp_path).run()
    assert any("LocalSentinel" in obj for obj in _points(result, "out"))


def test_fastapi_routes_depends_and_star_import() -> None:
    result = PointerAnalysis("""
from fastapi import *

app = FastAPI()

class DB: pass
db_inst = DB()

def get_db():
    return db_inst

@app.get("/items")
async def read_items(request: Request, db=Depends(get_db)):
    q = request.query_params.get("q")
    return db
""").run()

    assert result.complete
    assert not result.unknown_details()
    callees = {callee for _, callee in result.call_edges()}
    assert any("get_db" in c for c in callees)
    assert any("read_items" in c for c in callees)


def test_flask_and_django_web_models() -> None:
    flask_result = PointerAnalysis("""
from flask import Flask, request, jsonify

app = Flask(__name__)

@app.route("/hello")
def hello():
    val = request.args.get("x")
    return jsonify({"v": val})
""").run()
    assert flask_result.complete
    assert any("hello" in callee for _, callee in flask_result.call_edges())

    django_result = PointerAnalysis("""
from django.http import HttpRequest
from django.shortcuts import render
from django.db import models

class Item(models.Model):
    pass

def index(req: HttpRequest):
    first_item = Item.objects.filter(active=True).first()
    return render(req, "index.html", {"item": first_item})

resp = index(HttpRequest())
""").run()
    assert django_result.complete
    assert django_result.points_to("resp")


def test_pydantic_basemodel_field_default_factory_and_validator() -> None:
    result = PointerAnalysis("""
from pydantic import BaseModel, Field, field_validator

class Marker: pass
m = Marker()

class User(BaseModel):
    name: str
    item: object = Field(default_factory=lambda: m)

    @field_validator("name")
    @classmethod
    def check_name(cls, v):
        return v

u = User(name="alice")
it = u.item
d = u.model_dump()
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "m") <= _points(result, "it")
    assert result.points_to("d")


def test_pydantic_factories_run_on_construction_and_receive_field_data() -> None:
    source = """
from pydantic import BaseModel, Field
class Source: pass
class Fallback: pass
supplied = Source()
fallback_value = Fallback()
seen = []
def factory(data):
    seen.append(data["source"])
    return data["source"]
class ReadDefault:
    def __call__(self, data):
        return data["fallback"]
class Parent(BaseModel):
    source: object
    fallback: object = Field(default=fallback_value)
class Child(Parent):
    computed: object = Field(default_factory=ReadDefault())
    unread: object = Field(default_factory=factory)
    items: list = Field(default_factory=list)
record = Child(source=supplied)
observed = seen[0]
derived = record.computed
record.items.append(supplied)
reloaded = record.items[0]
"""
    for policy in ("fifo", "lifo"):
        result = PointerAnalysis(source, worklist_policy=policy).run()
        supplied = _points(result, "supplied")
        fallback = _points(result, "fallback_value")
        assert supplied and _points(result, "observed") == supplied
        assert fallback and fallback <= _points(result, "derived")
        assert supplied.isdisjoint(_points(result, "derived"))
        assert supplied <= _points(result, "reloaded")
        assert not result.unknown_details()


def test_pydantic_model_copy_and_inherited_field_dump() -> None:
    result = PointerAnalysis("""
from pydantic import BaseModel, Field
class Original: pass
class Replacement: pass
class Default: pass
original = Original()
replacement = Replacement()
default_marker = Default()
class Parent(BaseModel):
    item: object
    fallback: object = Field(default_factory=lambda: default_marker)
class Child(Parent): pass
source = Child(item=original)
clone = source.model_copy(update={"item": replacement})
legacy = source.copy(update={"item": replacement})
updated = clone.item
legacy_updated = legacy.item
unchanged = source.item
dumped = source.model_dump()["fallback"]
legacy_dumped = source.dict()["fallback"]
""").run()
    replacement = _points(result, "replacement")
    assert replacement and replacement <= _points(result, "updated")
    assert replacement <= _points(result, "legacy_updated")
    assert _points(result, "unchanged") == _points(result, "original")
    assert _points(result, "source").isdisjoint(_points(result, "clone"))
    default = _points(result, "default_marker")
    assert default and default <= _points(result, "dumped")
    assert default <= _points(result, "legacy_dumped")
    assert not any("AllocKind.METHOD" in obj for obj in _points(result, "dumped"))


def test_gradio_event_inputs_callback_and_multiple_outputs():
    result = PointerAnalysis("""
import gradio as gr
class Marker: pass
marker = Marker()
seen = []
def respond(value):
    seen.append(value)
    return "done", value
with gr.Blocks():
    with gr.Tabs():
        with gr.TabItem("demo"):
            src = gr.State(value=marker)
            dst = gr.State()
            text = gr.Textbox()
            gr.Button("send").click(respond, inputs=[src], outputs=[text, dst])
observed = seen[0]
stored = dst.value
""").run()
    marker = _points(result, "marker")
    assert marker and marker <= _points(result, "observed")
    assert marker <= _points(result, "stored")
    assert not result.unknown_details()


def test_streamlit_callbacks_and_shared_session_state():
    result = PointerAnalysis("""
import streamlit as st
class Marker: pass
marker = Marker()
seen = []
def record(*, value):
    seen.append(value)
selected = st.selectbox("Choose", [marker])
multiple = st.multiselect("Choices", [marker])[0]
st.button("Send", on_click=record, kwargs={"value": marker})
clicked = seen[0]
st.session_state.current = marker
keyed = st.session_state["current"]
st.session_state["previous"] = marker
named = st.session_state.previous
with st.spinner("Wait"):
    column = st.columns(2)[1]
""").run()
    marker = _points(result, "marker")
    assert marker
    for name in ("selected", "multiple", "clicked", "keyed", "named"):
        assert marker <= _points(result, name)
    assert _points(result, "column")
    assert not result.unknown_details()


def test_click_command_group_and_bare_decorator() -> None:
    result = PointerAnalysis("""
import click

class Marker: pass
x = Marker()

@click.command()
@click.option("--name", default="world")
def greet(name):
    return name

@click.group()
def cli():
    return "root"

@cli.command()
@click.option("--flag")
def sub(flag):
    return flag

@click.command
def bare():
    return x

res = greet(x)
cli()
sub()
bare_res = bare()
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "x") <= _points(result, "res")
    assert _points(result, "x") <= _points(result, "bare_res")


def test_http_clients_context_managers() -> None:
    result = PointerAnalysis("""
import requests
import httpx
import aiohttp

with requests.Session() as s:
    r = s.get("https://example.com")
    data = r.json()

async def fetch():
    async with httpx.AsyncClient() as hc:
        resp = await hc.get("https://example.com")
        j1 = resp.json()
    async with aiohttp.ClientSession() as ac:
        async with ac.get("https://example.com") as aresp:
            j2 = await aresp.json()
    return j1, j2

out = fetch()
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("data")


def test_sqlalchemy_and_torch_nn_module_forward() -> None:
    result = PointerAnalysis("""
import torch
import torch.nn as nn
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, declarative_base

Base = declarative_base()
class Row(Base):
    pass

engine = create_engine("sqlite://")
with Session(engine) as session:
    rows = session.query(Row).filter().all()

class Net(nn.Module):
    def forward(self, x):
        return x

class Marker: pass
m = Marker()
net = Net()
out = net(m)
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("rows")
    assert _points(result, "m") <= _points(result, "out")
    assert any("forward" in callee for _, callee in result.call_edges())


def test_ecosystem_utilities_data_and_pytest() -> None:
    result = PointerAnalysis("""
import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image
from tqdm import tqdm
from typing_extensions import Annotated, cast, dataclass_transform

class Marker: pass
m = Marker()

arr = np.zeros((2, 2))
df = pd.read_csv("data.csv")
cfg = yaml.safe_load("a: 1")
with Image.open("img.png") as img:
    converted = img.convert("RGB")

for item in tqdm([m]):
    looped = item

@dataclass_transform()
class BaseDC: pass

@pytest.mark.parametrize("v", [1])
def test_sample(v):
    with pytest.raises(ValueError):
        pass

casted = cast(Annotated[Marker, "tag"], m)
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("arr")
    assert result.points_to("df")
    assert result.points_to("cfg")
    assert result.points_to("converted")
    assert _points(result, "m") <= _points(result, "looped")
    assert _points(result, "m") <= _points(result, "casted")


def test_pyi_stub_ingestion_synthesizes_executable_kcfa_stubs(tmp_path: Path) -> None:
    cfg_root = tmp_path / "config"
    (cfg_root / "alias").mkdir(parents=True)
    pyi_root = tmp_path / "pyi"
    pyi_root.mkdir()
    (pyi_root / "typedlib.pyi").write_text(
        "from typing import Self\n"
        "class Client:\n"
        "    def __init__(self, endpoint: str) -> None: ...\n"
        "    def configure(self, timeout: int) -> Self: ...\n"
        "    def fetch_map(self) -> dict[str, str]: ...\n"
        "def make_client(endpoint: str) -> Client: ...\n",
        encoding="utf-8",
    )
    stub_dir = tmp_path / "stubs"
    manifest = generate_framework_stubs(
        stub_dir,
        config_root=cfg_root,
        include_sibling_configs=False,
        pyi_roots=[pyi_root],
    )
    assert "typedlib" in manifest["modules"]

    entry = tmp_path / "app.py"
    entry.write_text(
        "from typedlib import make_client\n"
        "client = make_client('https://example.test')\n"
        "configured = client.configure(5)\n"
        "payload = configured.fetch_map()\n",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        framework_stub_paths=[stub_dir],
    ).run()
    assert result.complete
    assert _points(result, "client") <= _points(result, "configured")
    assert result.points_to("payload")


def test_async_cli_tools_anyio_typer_mcp_and_tenacity() -> None:
    result = PointerAnalysis("""
import anyio
import typer
from mcp.server.fastmcp import FastMCP
from tenacity import retry, stop_after_attempt

class Marker: pass
m = Marker()

seen = []

async def worker(val):
    seen.append(val)
    return val

def sync_job(val):
    return val

async def orchestrate():
    async with anyio.create_task_group() as tg:
        tg.start_soon(worker, m)
    return await anyio.to_thread.run_sync(sync_job, m)

cli = typer.Typer()

@cli.command()
def greet(name: str):
    return name

mcp = FastMCP("demo")

@mcp.tool()
def echo_tool(val):
    return val

@retry
def flaky_bare(val):
    return val

@retry(stop=stop_after_attempt(2))
def flaky_opts(val):
    return val

async_out = orchestrate()
cmd_out = greet(m)
cli()
tool_out = echo_tool(m)
bare_out = flaky_bare(m)
opts_out = flaky_opts(m)
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "m") <= _points(result, "cmd_out")
    assert _points(result, "m") <= _points(result, "tool_out")
    assert _points(result, "m") <= _points(result, "bare_out")
    assert _points(result, "m") <= _points(result, "opts_out")
    callees = {callee for _, callee in result.call_edges()}
    assert any("worker" in c for c in callees)
    assert any("sync_job" in c for c in callees)


def test_scientific_ui_cloud_security_and_extended_submodules() -> None:
    result = PointerAnalysis("""
import matplotlib.pyplot as plt
import torch.distributed as dist
import torch.nn.init as init
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from datasets import load_dataset
from torchvision import transforms
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from rich.text import Text
from rich.prompt import Prompt
from sqlalchemy.exc import IntegrityError
from django.core.exceptions import ValidationError
from django.views.decorators.csrf import csrf_exempt
from pydantic.v1 import BaseModel as V1Model
from fastapi.exceptions import HTTPException
from PIL import ImageDraw, Image
from cryptography.fernet import Fernet
import jwt
from pypdf import PdfReader
import psutil
from anthropic import Anthropic
from google import genai
import aiofiles

class Marker: pass
m = Marker()

fig, ax = plt.subplots()
pipe = make_pipeline(StandardScaler())
scaled = pipe.fit_transform(m)
ds = load_dataset("demo")
tx = transforms.Compose([transforms.ToTensor()])
tx_out = tx(m)
doc = Document(page_content="hi", metadata={})
parser = StrOutputParser()
parsed = parser.invoke("ok")
t = Text("hello").append(" world")
img = Image.new("RGB", (10, 10))
draw = ImageDraw.Draw(img)
token = Fernet(b"key").encrypt(b"data")
decoded = jwt.decode(token, "k")
reader = PdfReader("a.pdf")
pdf_text = reader.pages[0].extract_text()
cpus = psutil.cpu_count()
gclient = genai.Client()
aclient = Anthropic()

@csrf_exempt
def view(req):
    return m

dist.is_initialized()
v_out = view(m)
init_out = init.zeros_(m)

async def read_async():
    async with aiofiles.open("x.txt") as f:
        return await f.read()

a_out = read_async()
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "m") <= _points(result, "scaled")
    assert _points(result, "m") <= _points(result, "tx_out")
    assert _points(result, "m") <= _points(result, "v_out")
    assert _points(result, "m") <= _points(result, "init_out")
    assert result.points_to("decoded")
    assert result.points_to("pdf_text")
    assert result.points_to("fig")
    assert result.points_to("ax")


def test_fastapi_depends_sync_async_and_generator_providers() -> None:
    result = PointerAnalysis("""
from fastapi import Depends, Security

class SyncVal: pass
class AsyncVal: pass
class YieldVal: pass
class SecVal: pass

sv = SyncVal()
av = AsyncVal()
yv = YieldVal()
secv = SecVal()

def get_sync():
    return sv

async def get_async():
    return av

def get_yield():
    try:
        yield yv
    finally:
        pass

async def get_sec():
    return secv

s_out = Depends(get_sync)
a_out = Depends(get_async)
y_out = Depends(get_yield)
sec_out = Security(get_sec)
empty_out = Depends()
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "sv") <= _points(result, "s_out")
    assert _points(result, "av") <= _points(result, "a_out")
    assert _points(result, "yv") <= _points(result, "y_out")
    assert _points(result, "secv") <= _points(result, "sec_out")
    assert result.points_to("empty_out")


def test_bare_method_decorators_click_typer_fastmcp_and_celery() -> None:
    result = PointerAnalysis("""
import click
import typer
from celery import Celery
from mcp.server.fastmcp import FastMCP

class Marker: pass
m = Marker()

@click.group
def cli():
    pass

@cli.command
def subcmd(x):
    return x

@cli.group
def subgroup():
    pass

tapp = typer.Typer()

@tapp.command
def tcmd(x):
    return x

mcp = FastMCP("demo")

@mcp.tool
def tool_fn(x):
    return x

capp = Celery("worker")

@capp.task
def bg_job(x):
    return x

sub_out = subcmd(m)
tcmd_out = tcmd(m)
tool_out = tool_fn(m)
bg_out = bg_job.delay(m).get()
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "m") <= _points(result, "sub_out")
    assert _points(result, "m") <= _points(result, "tcmd_out")
    assert _points(result, "m") <= _points(result, "tool_out")
    assert _points(result, "m") <= _points(result, "bg_out")


def test_vendored_mypy_extensions_pyi_ingestion() -> None:
    result = PointerAnalysis("""
from mypy_extensions import Arg, FlexibleAlias, TypedDict, i64, mypyc_attr, trait

class Marker: pass
m = Marker()

@trait
class Mixin:
    def keep(self, x):
        return x

@mypyc_attr(serializable=True)
class Model:
    def run(self, x):
        return x

alias_ty = FlexibleAlias[int, str]
num = i64(1) + i64(2)
td = TypedDict("User", {"id": int})
arg_ty = Arg(Marker, "m")
res_m = Model().run(m)
res_t = Mixin().keep(m)
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("alias_ty")
    assert result.points_to("num")
    assert result.points_to("td")
    assert _points(result, "Marker") <= _points(result, "arg_ty")
    assert _points(result, "m") <= _points(result, "res_m")
    assert _points(result, "m") <= _points(result, "res_t")


def test_attrs_celery_redis_serialization_and_structlog() -> None:
    result = PointerAnalysis("""
import attr
import attrs
import cattrs
import msgpack
import orjson
import redis
import redis.asyncio as aioredis
import structlog
import tomli
from celery import Celery, shared_task

class Marker: pass
m = Marker()

def make_marker():
    return m

@attrs.define
class Item:
    items = attrs.field(factory=make_marker)

@attr.s(auto_attribs=True)
class LegacyItem:
    val = attr.ib(default=m)

inst = Item()
field_val = inst.items
evolved = attrs.evolve(inst, tag="ok")
cat_out = cattrs.structure(m, Item)

capp = Celery("tasks")

@capp.task(bind=False)
def add_item(x):
    return x

@shared_task
def shared_job(x):
    return x

delayed = add_item.apply_async(args=(m,)).get()
shared_out = shared_job.delay(m).get()

r = redis.Redis.from_url("redis://localhost:6379/0")
r_val = r.get("k")

async def async_redis():
    ar = aioredis.from_url("redis://localhost:6379/0")
    return await ar.hgetall("h")

ar_out = async_redis()
oj = orjson.loads(orjson.dumps({"a": 1}))
mp = msgpack.unpackb(msgpack.packb({"a": 1}))
tm = tomli.loads("a = 1")
log = structlog.get_logger("app").bind(k="v")
log.info("ok")
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert _points(result, "m") <= _points(result, "field_val")
    assert _points(result, "inst") <= _points(result, "evolved")
    assert _points(result, "m") <= _points(result, "cat_out")
    assert _points(result, "m") <= _points(result, "delayed")
    assert _points(result, "m") <= _points(result, "shared_out")
    assert result.points_to("r_val")
    assert result.points_to("oj")
    assert result.points_to("mp")
    assert result.points_to("tm")


def test_ml_ops_cloud_docs_and_new_submodules() -> None:
    result = PointerAnalysis("""
import numpy as np
import pandas as pd
import torch
import triton
import wandb
from accelerate import Accelerator
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
import chromadb
from docutils.core import publish_parts
import einops
import git
import hydra
import nltk
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from pydantic.networks import HttpUrl
from pydantic.types import SecretStr
from pydub import AudioSegment
from starlette.concurrency import run_in_threadpool
from tokenizers import Tokenizer

class Marker: pass
m = Marker()

cfg = OmegaConf.create({"lr": 1e-3})
seen_cfg = []

@hydra.main(config_path="conf", config_name="cfg")
def run_hydra(c):
    seen_cfg.append(c)
    return c

h_out = run_hydra()

@triton.jit
def kernel(x):
    return x

k_out = kernel(m)
ein_out = einops.rearrange(m, "b c -> c b")

acc = Accelerator()
prep_single = acc.prepare(m)
prep_a, prep_b = acc.prepare(m, cfg)

class BaseM:
    def __call__(self, x):
        return x

peft_m = get_peft_model(BaseM(), LoraConfig())
peft_out = peft_m(m)

fft_arr = np.fft.fft(np.zeros((4,)))
is_num = pd.api.types.is_numeric_dtype(fft_arr)

@torch.jit.script
def scripted_fn(x):
    return x

jit_out = scripted_fn(m)

def sync_work(x):
    return x

async def call_pool():
    return await run_in_threadpool(sync_work, m)

pool_out = call_pool()
secret = SecretStr("tok").get_secret_value()
url = HttpUrl("https://example.com")
tok = Tokenizer.from_pretrained("bert-base-uncased").encode("hello")
tokens = nltk.word_tokenize("hello world")
repo = git.Repo(".")
blob_client = BlobServiceClient.from_connection_string("cs").get_blob_client("c", "b")
cred = DefaultAzureCredential().get_token("scope")
chroma_res = chromadb.Client().get_or_create_collection("docs").query(query_texts=["hi"])
wb = wandb.init(project="demo")
seg = AudioSegment.silent(duration=100)
parts = publish_parts("*hi*")
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("h_out")
    assert _points(result, "m") <= _points(result, "k_out")
    assert _points(result, "m") <= _points(result, "ein_out")
    assert _points(result, "m") <= _points(result, "prep_single")
    assert _points(result, "m") <= _points(result, "prep_a")
    assert _points(result, "m") <= _points(result, "peft_out")
    assert _points(result, "m") <= _points(result, "jit_out")
    assert result.points_to("fft_arr")
    assert result.points_to("secret")
    assert result.points_to("url")
    assert result.points_to("tok")
    assert result.points_to("tokens")
    assert result.points_to("repo")
    assert result.points_to("blob_client")
    assert result.points_to("cred")
    assert result.points_to("chroma_res")
    assert result.points_to("wb")
    assert result.points_to("seg")
    assert result.points_to("parts")


def test_from_import_exact_case_not_shadowed_by_submodule() -> None:
    result = PointerAnalysis("""
from boto3 import Session
from fastapi import Security

async def get_user():
    return "u"

sess = Session()
sec = Security(get_user)
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("sess")
    assert result.points_to("sec")


def test_manimlib_star_import_and_scene_methods() -> None:
    result = PointerAnalysis("""
from manimlib.imports import *

class Intro(Scene):
    def construct(self):
        sq = Square().shift(UP).set_color(BLUE)
        self.play(ShowCreation(sq))
        return sq

res = Intro().construct()
""").run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("res")


def test_pyi_container_union_and_relative_imports(tmp_path: Path) -> None:
    cfg_root = tmp_path / "config"
    (cfg_root / "alias").mkdir(parents=True)
    pyi_pkg = tmp_path / "pyi" / "pkg"
    pyi_pkg.mkdir(parents=True)
    (pyi_pkg / "__init__.pyi").write_text("", encoding="utf-8")
    (pyi_pkg / "models.pyi").write_text(
        "class Item:\n" "    def tag(self) -> str: ...\n",
        encoding="utf-8",
    )
    (pyi_pkg / "client.pyi").write_text(
        "from typing import Optional\n"
        "from .models import Item\n"
        "class LocalBox:\n"
        "    def ping(self) -> str: ...\n"
        "class Session:\n"
        "    def get_boxes(self) -> list[LocalBox] | None: ...\n"
        "    def get_box_map(self) -> dict[str, LocalBox]: ...\n"
        "def maybe_box() -> Optional[LocalBox]: ...\n"
        "def make_item() -> Item | None: ...\n"
        "def make_items() -> list[Item]: ...\n",
        encoding="utf-8",
    )
    stub_dir = tmp_path / "stubs"
    generate_framework_stubs(
        stub_dir,
        config_root=cfg_root,
        include_sibling_configs=False,
        pyi_roots=[tmp_path / "pyi"],
    )
    entry = tmp_path / "app.py"
    entry.write_text(
        "from pkg.client import Session, make_items, maybe_box\n"
        "s = Session()\n"
        "boxes = s.get_boxes()\n"
        "first_tag = boxes[0].ping()\n"
        "bmap = s.get_box_map()\n"
        "mapped_tag = bmap['k'].ping()\n"
        "single = maybe_box()\n"
        "single_tag = single.ping()\n"
        "item_tag = make_items()[0].tag()\n",
        encoding="utf-8",
    )
    result = PointerAnalysis.from_project(
        entry,
        project_path=tmp_path,
        framework_stub_paths=[stub_dir],
    ).run()

    assert result.complete
    assert not result.unknown_details()
    assert result.points_to("first_tag")
    assert result.points_to("mapped_tag")
    assert result.points_to("single_tag")
    assert result.points_to("item_tag")


def test_extract_alias_spec_from_package(tmp_path: Path) -> None:
    import jsonschema

    pkg = tmp_path / "samplelib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "class Service:\n"
        "    def __enter__(self):\n"
        "        return self\n"
        "    def __exit__(self, *args):\n"
        "        return None\n"
        "    def run(self) -> str:\n"
        "        return 'ok'\n"
        "def connect(url: str) -> Service:\n"
        "    return Service()\n",
        encoding="utf-8",
    )
    spec = extract_alias_spec_from_package(pkg, "samplelib")
    schema = json.loads((DEFAULT_CONFIG_ROOT / "alias" / "framework-model.schema.json").read_text())
    jsonschema.validate(instance=spec, schema=schema)
    mod = spec["modules"]["samplelib"]
    assert mod["classes"]["Service"]["context_manager"] == "self"
    assert mod["functions"]["connect"]["target_class"] == "Service"


def test_pydantic_field_and_private_attr_isolation() -> None:
    result = PointerAnalysis("""
from pydantic import BaseModel, Field, PrivateAttr

class ToolBox:
    def run_tool(self):
        return "tool"

class ModelClient:
    def complete(self):
        return "client"

class PrivState:
    pass

class Agent(BaseModel):
    tools: ToolBox = Field(default_factory=ToolBox)
    client: ModelClient = Field(default_factory=ModelClient)
    _state: PrivState = PrivateAttr(default_factory=PrivState)

class SubAgent(BaseModel):
    tools: ToolBox = Field(default_factory=ToolBox)

a = Agent()
t = a.tools
c = a.client
s = a._state
sub_t = SubAgent().tools
""").run()

    assert result.complete
    assert not [u for u in result.unknown_details() if u.get("kind") == "invalid_call"]
    t_pts = _points(result, "t")
    c_pts = _points(result, "c")
    s_pts = _points(result, "s")
    sub_t_pts = _points(result, "sub_t")
    assert any("ToolBox" in obj for obj in t_pts)
    assert not any("ModelClient" in obj or "PrivState" in obj for obj in t_pts)
    assert any("ModelClient" in obj for obj in c_pts)
    assert not any("ToolBox" in obj or "PrivState" in obj for obj in c_pts)
    assert any("PrivState" in obj for obj in s_pts)
    assert not any("ToolBox" in obj or "ModelClient" in obj for obj in s_pts)
    assert any("ToolBox" in obj for obj in sub_t_pts)
    assert not any("ModelClient" in obj for obj in sub_t_pts)


def test_fastapi_depends_injected_parameters_and_multi_arity(tmp_path: Path) -> None:
    result = PointerAnalysis("""
from typing import Annotated
from fastapi import Depends, FastAPI, Request

class AuthState:
    pass

class DBConn:
    pass

auth_state = AuthState()
db_conn = DBConn()

def get_db():
    return db_conn

def get_auth_manager(request: Request):
    return auth_state

def _simple_auth() -> bool:
    return True

flag = True
if flag:
    def authenticated(
        _simple_authentication: Annotated[bool, Depends(_simple_auth)],
    ) -> bool:
        return _simple_authentication
else:
    def authenticated() -> bool:
        return True

def use_db(db=Depends(get_db)):
    return db

mgr = Depends(get_auth_manager)
auth_res = Depends(authenticated)
db_res = use_db()
""").run()

    assert result.complete
    assert not [u for u in result.unknown_details() if u.get("kind") == "invalid_call"]
    assert any("AuthState" in obj for obj in _points(result, "mgr"))
    assert result.points_to("auth_res")
    db_pts = _points(result, "db_res")
    assert any("DBConn" in obj for obj in db_pts)
    assert not any("fastapi.Depends." in obj for obj in db_pts)
