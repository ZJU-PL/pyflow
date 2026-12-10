"""Bundled stub for ``email``."""

from email import generator as generator
from email import header as header
from email import message as message
from email import mime as mime
from email import parser as parser
from email import policy as policy
from email import utils as utils
from email.generator import BytesGenerator, Generator
from email.message import EmailMessage, Message
from email.mime.application import MIMEApplication
from email.mime.audio import MIMEAudio
from email.mime.base import MIMEBase
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.parser import (
    BytesFeedParser,
    BytesParser,
    FeedParser,
    Parser,
    message_from_binary_file,
    message_from_bytes,
    message_from_file,
    message_from_string,
)
