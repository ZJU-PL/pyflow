"""Monotone relation tables and unified ``FactStore`` for k-CFA pointer analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from ..points_to_set import PointsToSet

__all__ = [
    "FactCursor",
    "FactDelta",
    "FactStore",
    "PointsToRelation",
    "RelationMap",
    "RelationMultiMap",
    "RelationSeq",
    "RelationSet",
    "RelationTable",
]


@dataclass(frozen=True)
class FactCursor:
    """Epoch + per-relation journal offsets for incremental delta snapshots."""

    epoch: int
    positions: Tuple[Tuple[str, int], ...]


@dataclass(frozen=True)
class FactDelta:
    """Immutable snapshot of relation deltas produced by ``FactStore``."""

    entries: Tuple[Tuple[str, Any], ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.entries

    def get(self, name: str, default: Any = None) -> Any:
        for rel_name, value in self.entries:
            if rel_name == name:
                return value
        return default

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.entries)


class RelationTable:
    """Base contract for monotone relation containers registered in ``FactStore``."""

    def _init_relation(
        self,
        *,
        name: str,
        store: Optional["FactStore"] = None,
        export_in_summary: bool = True,
        hydrate_in_summary: bool = True,
    ) -> None:
        self.name = name
        self._store = store
        self.export_in_summary = export_in_summary
        self.hydrate_in_summary = hydrate_in_summary
        self._subscribers: List[Callable[[Any], None]] = []
        self._track_history: bool = store._track_history if store is not None else True
        self._track_local: bool = store._track_local if store is not None else False

    @property
    def _in_external_hydrate(self) -> bool:
        return self._store is not None and self._store._in_external_hydrate > 0

    def _bump_epoch(self) -> None:
        if self._store is not None:
            self._store._epoch += 1

    def enable_history_tracking(self) -> None:
        self._track_history = True

    def subscribe(self, callback: Callable[[Any], None]) -> None:
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def notify_subscribers(self, delta: Any) -> None:
        if not self._subscribers or not delta:
            return
        for callback in tuple(self._subscribers):
            callback(delta)

    def cursor(self) -> int:
        if not self._track_history:
            self.enable_history_tracking()
        return self._current_cursor()

    def _current_cursor(self) -> int:
        raise NotImplementedError

    def snapshot_since(self, cursor: int) -> Tuple[Any, int]:
        raise NotImplementedError

    def extract_unhydrated(self) -> Any:
        raise NotImplementedError

    def hydrate(self, delta: Any, *, mark_hydrated: bool = False) -> Tuple[Any, bool]:
        raise NotImplementedError


class RelationSet(set, RelationTable):
    """Monotone set relation supporting cursor deltas, baseline exclusion, and subscriptions."""

    def __init__(
        self,
        iterable: Iterable[Any] = (),
        *,
        name: str = "",
        store: Optional["FactStore"] = None,
        export_in_summary: bool = True,
        hydrate_in_summary: bool = True,
    ) -> None:
        set.__init__(self)
        self._init_relation(
            name=name,
            store=store,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self._ordered: List[Any] = []
        self._local_items: List[Any] = []
        self._hydrated: Set[Any] = set()
        if iterable:
            self.update(iterable)

    def enable_history_tracking(self) -> None:
        if self._track_history:
            return
        self._track_history = True
        if len(self._ordered) < len(self):
            seen = set(self._ordered)
            for item in self:
                if item not in seen:
                    self._ordered.append(item)

    def _current_cursor(self) -> int:
        return len(self._ordered)

    def insert(self, item: Any) -> bool:
        """Add ``item`` if absent and return whether the relation grew."""
        if item in self:
            return False
        set.add(self, item)
        if self._track_history:
            self._ordered.append(item)
        external = self._in_external_hydrate
        if self._track_local and not external:
            self._local_items.append(item)
        self._bump_epoch()
        if not external and self._subscribers:
            self.notify_subscribers((item,))
        return True

    def add(self, item: Any) -> None:
        self.insert(item)

    def update(self, *iterables: Iterable[Any]) -> None:
        added: List[Any] = []
        external = self._in_external_hydrate
        for iterable in iterables:
            for item in iterable:
                if item in self:
                    continue
                set.add(self, item)
                if self._track_history:
                    self._ordered.append(item)
                if self._track_local and not external:
                    self._local_items.append(item)
                added.append(item)
        if added:
            self._bump_epoch()
            if not external and self._subscribers:
                self.notify_subscribers(tuple(added))

    def snapshot_since(self, cursor: int) -> Tuple[FrozenSet[Any], int]:
        if not self._track_history:
            self.enable_history_tracking()
        end = len(self._ordered)
        if cursor >= end:
            return frozenset(), end
        return frozenset(self._ordered[cursor:end]), end

    def extract_unhydrated(self) -> FrozenSet[Any]:
        if not self._local_items:
            return frozenset()
        if not self._hydrated:
            return frozenset(self._local_items)
        return frozenset(item for item in self._local_items if item not in self._hydrated)

    def hydrate(self, delta: Any, *, mark_hydrated: bool = False) -> Tuple[Tuple[Any, ...], bool]:
        if not delta:
            return (), False
        if mark_hydrated:
            self._hydrated.update(delta)
        if not self:
            set.update(self, delta)
            added = tuple(self)
            if added:
                if self._track_history:
                    self._ordered.extend(added)
                self._bump_epoch()
            return added, bool(added)
        diff = (delta if isinstance(delta, (set, frozenset)) else set(delta)) - self
        if diff:
            set.update(self, diff)
            added = tuple(diff)
            if self._track_history:
                self._ordered.extend(added)
            self._bump_epoch()
            return added, True
        return (), False


class RelationMap(dict, RelationTable):
    """Monotone key-value relation with optional lattice join/diff functions."""

    def __init__(
        self,
        mapping: Any = (),
        *,
        name: str = "",
        store: Optional["FactStore"] = None,
        merge_fn: Optional[Callable[[Any, Any], Tuple[Any, bool]]] = None,
        diff_fn: Optional[Callable[[Any, Any], Any]] = None,
        value_filter: Optional[Callable[[Any], bool]] = None,
        export_in_summary: bool = True,
        hydrate_in_summary: bool = True,
    ) -> None:
        dict.__init__(self)
        self._init_relation(
            name=name,
            store=store,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self._merge_fn = merge_fn
        self._diff_fn = diff_fn
        self._value_filter = value_filter
        self._history_keys: List[Any] = []
        self._local_keys: Set[Any] = set()
        self._hydrated: Dict[Any, Any] = {}
        if mapping:
            self.update(mapping)

    def enable_history_tracking(self) -> None:
        if self._track_history:
            return
        self._track_history = True
        if not self._history_keys and len(self) > 0:
            self._history_keys.extend(self.keys())

    def _current_cursor(self) -> int:
        return len(self._history_keys)

    def _put_internal(self, key: Any, value: Any, *, external: bool) -> Tuple[Any, bool]:
        if key in self:
            old_val = dict.__getitem__(self, key)
            if self._merge_fn is not None:
                merged, changed = self._merge_fn(old_val, value)
                if not changed:
                    return old_val, False
                new_val = merged
            else:
                if old_val == value:
                    return old_val, False
                new_val = value
        else:
            new_val = value
        dict.__setitem__(self, key, new_val)
        if self._track_history:
            self._history_keys.append(key)
        if self._track_local and not external:
            self._local_keys.add(key)
        self._bump_epoch()
        return new_val, True

    def put(self, key: Any, value: Any) -> bool:
        """Insert or join ``key -> value``, returning True iff the stored value changed."""
        external = self._in_external_hydrate
        new_val, changed = self._put_internal(key, value, external=external)
        if changed and not external and self._subscribers:
            self.notify_subscribers({key: new_val})
        return changed

    def __setitem__(self, key: Any, value: Any) -> None:
        self.put(key, value)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key in self:
            return dict.__getitem__(self, key)
        self.put(key, default)
        return dict.__getitem__(self, key)

    def update(self, *args: Any, **kwargs: Any) -> None:
        items = dict(*args, **kwargs)
        if not items:
            return
        external = self._in_external_hydrate
        changed_map: Dict[Any, Any] = {}
        for key, value in items.items():
            new_val, changed = self._put_internal(key, value, external=external)
            if changed:
                changed_map[key] = new_val
        if changed_map and not external and self._subscribers:
            self.notify_subscribers(changed_map)

    def snapshot_since(self, cursor: int) -> Tuple[Dict[Any, Any], int]:
        if not self._track_history:
            self.enable_history_tracking()
        end = len(self._history_keys)
        if cursor >= end:
            return {}, end
        vfilter = self._value_filter
        result: Dict[Any, Any] = {}
        for key in dict.fromkeys(self._history_keys[cursor:end]):
            val = dict.__getitem__(self, key)
            if vfilter is None or vfilter(val):
                result[key] = val
        return result, end

    def extract_unhydrated(self) -> Dict[Any, Any]:
        if not self._local_keys:
            return {}
        vfilter = self._value_filter
        result: Dict[Any, Any] = {}
        hydrated = self._hydrated
        for key in self._local_keys:
            if key not in self:
                continue
            cur = dict.__getitem__(self, key)
            if vfilter is not None and not vfilter(cur):
                continue
            if key not in hydrated:
                result[key] = cur
                continue
            prev = hydrated[key]
            if cur == prev:
                continue
            if self._diff_fn is not None:
                diff = self._diff_fn(cur, prev)
                if diff:
                    result[key] = diff
            else:
                result[key] = cur
        return result

    def hydrate(self, delta: Any, *, mark_hydrated: bool = False) -> Tuple[Dict[Any, Any], bool]:
        if not delta:
            return {}, False
        hydrated = self._hydrated
        merge_fn = self._merge_fn
        if self._value_filter is None and self._diff_fn is None:
            if not self or self.keys().isdisjoint(delta):
                dict.update(self, delta)
                if mark_hydrated:
                    if not hydrated or merge_fn is None:
                        hydrated.update(delta)
                    else:
                        for key, value in delta.items():
                            prev_h = hydrated.get(key)
                            if prev_h is not None:
                                hydrated[key], _ = merge_fn(prev_h, value)
                            else:
                                hydrated[key] = value
                if self._track_history:
                    self._history_keys.extend(delta.keys())
                self._bump_epoch()
                return dict(delta), True
            changed_map: Dict[Any, Any] = {}
            track_history = self._track_history
            history_keys = self._history_keys
            dict_setitem = dict.__setitem__
            dict_contains = dict.__contains__
            any_new_disjoint = False
            for key, value in delta.items():
                if mark_hydrated:
                    if merge_fn is not None and key in hydrated:
                        hydrated[key], _ = merge_fn(hydrated[key], value)
                    else:
                        hydrated[key] = value
                if not dict_contains(self, key):
                    dict_setitem(self, key, value)
                    changed_map[key] = value
                    if track_history:
                        history_keys.append(key)
                    any_new_disjoint = True
                else:
                    new_val, changed = self._put_internal(key, value, external=True)
                    if changed:
                        changed_map[key] = new_val
            if any_new_disjoint:
                self._bump_epoch()
            return changed_map, bool(changed_map)
        changed_map = {}
        for key, value in delta.items():
            if mark_hydrated:
                if merge_fn is not None and key in hydrated:
                    hydrated[key], _ = merge_fn(hydrated[key], value)
                else:
                    hydrated[key] = value
            new_val, changed = self._put_internal(key, value, external=True)
            if changed:
                changed_map[key] = new_val
        return changed_map, bool(changed_map)


class _MultiMapSetBucket(set):
    """Set bucket returned by ``RelationMultiMap[key]`` tracking additions back to parent."""

    __slots__ = ("_owner", "_key")

    def __init__(self, owner: "RelationMultiMap", key: Any) -> None:
        set.__init__(self)
        self._owner = owner
        self._key = key

    def add(self, value: Any) -> None:
        if value in self:
            return
        set.add(self, value)
        self._owner._record_added(self._key, (value,))

    def update(self, *iterables: Iterable[Any]) -> None:
        added: List[Any] = []
        for iterable in iterables:
            for value in iterable:
                if value not in self:
                    set.add(self, value)
                    added.append(value)
        if added:
            self._owner._record_added(self._key, added)


class _OrderedUniqueBucket:
    """Insertion-ordered unique sequence bucket compatible with both set and list ops."""

    __slots__ = ("_owner", "_key", "_items", "_seen")

    def __init__(self, owner: "RelationMultiMap", key: Any) -> None:
        self._owner = owner
        self._key = key
        self._items: List[Any] = []
        self._seen: Set[Any] = set()

    def __contains__(self, item: Any) -> bool:
        return item in self._seen

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def __getitem__(self, index: Any) -> Any:
        return self._items[index]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _OrderedUniqueBucket):
            return self._items == other._items
        if isinstance(other, (list, tuple)):
            return list(self._items) == list(other)
        if isinstance(other, (set, frozenset)):
            return self._seen == other
        return False

    def append(self, value: Any) -> None:
        self.add(value)

    def add(self, value: Any) -> None:
        if value in self._seen:
            return
        self._seen.add(value)
        self._items.append(value)
        self._owner._record_added(self._key, (value,))

    def extend(self, iterable: Iterable[Any]) -> None:
        self.update(iterable)

    def update(self, *iterables: Iterable[Any]) -> None:
        added: List[Any] = []
        for iterable in iterables:
            for value in iterable:
                if value not in self._seen:
                    self._seen.add(value)
                    self._items.append(value)
                    added.append(value)
        if added:
            self._owner._record_added(self._key, added)


class RelationMultiMap(dict, RelationTable):
    """Monotone key -> collection relation supporting ``d[k].add(v)`` and deltas."""

    def __init__(
        self,
        *,
        name: str = "",
        store: Optional["FactStore"] = None,
        ordered: bool = False,
        export_in_summary: bool = True,
        hydrate_in_summary: bool = True,
    ) -> None:
        dict.__init__(self)
        self._init_relation(
            name=name,
            store=store,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self.ordered = ordered
        self._history: List[Tuple[Any, Any]] = []
        self._local_items: List[Tuple[Any, Any]] = []
        self._hydrated: Dict[Any, Set[Any]] = {}

    def enable_history_tracking(self) -> None:
        if self._track_history:
            return
        self._track_history = True
        if not self._history and len(self) > 0:
            for key, bucket in self.items():
                for val in bucket:
                    self._history.append((key, val))

    def _current_cursor(self) -> int:
        return len(self._history)

    def __missing__(self, key: Any) -> Any:
        bucket = _OrderedUniqueBucket(self, key) if self.ordered else _MultiMapSetBucket(self, key)
        dict.__setitem__(self, key, bucket)
        return bucket

    def _record_added(self, key: Any, added: Iterable[Any]) -> None:
        added_list = list(added)
        if not added_list:
            return
        if self._track_history:
            for val in added_list:
                self._history.append((key, val))
        external = self._in_external_hydrate
        if self._track_local and not external:
            for val in added_list:
                self._local_items.append((key, val))
        self._bump_epoch()
        if not external and self._subscribers:
            self.notify_subscribers(
                {key: tuple(added_list) if self.ordered else frozenset(added_list)}
            )

    def add(self, key: Any, value: Any) -> bool:
        bucket = self[key]
        before = len(bucket)
        bucket.add(value)
        return len(bucket) > before

    def update_key(self, key: Any, values: Iterable[Any]) -> bool:
        bucket = self[key]
        before = len(bucket)
        bucket.update(values)
        return len(bucket) > before

    def _group_pairs(
        self,
        pairs: Iterable[Tuple[Any, Any]],
        *,
        exclude: Optional[Dict[Any, Set[Any]]] = None,
    ) -> Dict[Any, Any]:
        grouped: Dict[Any, List[Any]] = {}
        seen_by_key: Dict[Any, Set[Any]] = {}
        for key, val in pairs:
            if exclude is not None and val in exclude.get(key, ()):
                continue
            seen = seen_by_key.get(key)
            if seen is None:
                seen = set()
                seen_by_key[key] = seen
                grouped[key] = []
            if val not in seen:
                seen.add(val)
                grouped[key].append(val)
        if self.ordered:
            return {key: tuple(vals) for key, vals in grouped.items()}
        return {key: frozenset(vals) for key, vals in grouped.items()}

    def snapshot_since(self, cursor: int) -> Tuple[Dict[Any, Any], int]:
        if not self._track_history:
            self.enable_history_tracking()
        end = len(self._history)
        if cursor >= end:
            return {}, end
        return self._group_pairs(self._history[cursor:end]), end

    def extract_unhydrated(self) -> Dict[Any, Any]:
        if not self._local_items:
            return {}
        return self._group_pairs(self._local_items, exclude=self._hydrated or None)

    def hydrate(self, delta: Any, *, mark_hydrated: bool = False) -> Tuple[Dict[Any, Any], bool]:
        if not delta:
            return {}, False
        added_map: Dict[Any, Any] = {}
        hydrated = self._hydrated
        ordered = self.ordered
        track_history = self._track_history
        history_extend = self._history.extend if track_history else None
        dict_get = dict.get
        for key, values in delta.items():
            if not values:
                continue
            if mark_hydrated:
                h_bucket = hydrated.get(key)
                if h_bucket is None:
                    hydrated[key] = set(values)
                else:
                    h_bucket.update(values)
            bucket = dict_get(self, key)
            if bucket is None:
                bucket = self[key]
                if ordered:
                    vals = list(dict.fromkeys(values))
                    bucket._seen.update(vals)
                    bucket._items.extend(vals)
                    if history_extend is not None:
                        history_extend((key, v) for v in vals)
                    added_map[key] = tuple(vals)
                else:
                    set.update(bucket, values)
                    if history_extend is not None:
                        history_extend((key, v) for v in bucket)
                    added_map[key] = frozenset(bucket)
                continue
            if ordered:
                newly_added: List[Any] = []
                b_seen = bucket._seen
                b_items = bucket._items
                for val in values:
                    if val not in b_seen:
                        b_seen.add(val)
                        b_items.append(val)
                        newly_added.append(val)
                if newly_added:
                    if history_extend is not None:
                        history_extend((key, v) for v in newly_added)
                    added_map[key] = tuple(newly_added)
            else:
                new_vals = values if isinstance(values, (set, frozenset)) else set(values)
                diff = new_vals - bucket
                if diff:
                    set.update(bucket, diff)
                    if history_extend is not None:
                        history_extend((key, v) for v in diff)
                    added_map[key] = diff if isinstance(diff, frozenset) else frozenset(diff)
        if added_map:
            self._bump_epoch()
        return added_map, bool(added_map)


class RelationSeq(list, RelationTable):
    """Append-only monotone sequence relation with optional deduplication."""

    def __init__(
        self,
        iterable: Iterable[Any] = (),
        *,
        name: str = "",
        store: Optional["FactStore"] = None,
        dedup: bool = False,
        export_in_summary: bool = True,
        hydrate_in_summary: bool = True,
    ) -> None:
        list.__init__(self)
        self._init_relation(
            name=name,
            store=store,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self.dedup = dedup
        self._seen: Set[Any] = set()
        self._local_items: List[Any] = []
        self._hydrated_seen: Set[Any] = set()
        if iterable:
            self.extend(iterable)

    def _current_cursor(self) -> int:
        return len(self)

    def append_item(self, item: Any) -> bool:
        """Append ``item`` (respecting ``dedup``) and return True if inserted."""
        if self.dedup:
            if item in self._seen:
                return False
            self._seen.add(item)
        list.append(self, item)
        external = self._in_external_hydrate
        if self._track_local and not external:
            self._local_items.append(item)
        self._bump_epoch()
        if not external and self._subscribers:
            self.notify_subscribers((item,))
        return True

    def append(self, item: Any) -> None:
        self.append_item(item)

    def extend(self, iterable: Iterable[Any]) -> None:
        added: List[Any] = []
        external = self._in_external_hydrate
        dedup = self.dedup
        seen = self._seen
        for item in iterable:
            if dedup:
                if item in seen:
                    continue
                seen.add(item)
            list.append(self, item)
            if self._track_local and not external:
                self._local_items.append(item)
            added.append(item)
        if added:
            self._bump_epoch()
            if not external and self._subscribers:
                self.notify_subscribers(tuple(added))

    def snapshot_since(self, cursor: int) -> Tuple[Tuple[Any, ...], int]:
        end = len(self)
        if cursor >= end:
            return (), end
        return tuple(self[cursor:end]), end

    def extract_unhydrated(self) -> Tuple[Any, ...]:
        if not self._local_items:
            return ()
        if not self.dedup or not self._hydrated_seen:
            return tuple(self._local_items)
        return tuple(item for item in self._local_items if item not in self._hydrated_seen)

    def hydrate(self, delta: Any, *, mark_hydrated: bool = False) -> Tuple[Tuple[Any, ...], bool]:
        if not delta:
            return (), False
        if mark_hydrated and self.dedup:
            self._hydrated_seen.update(delta)
        if not self.dedup:
            added = tuple(delta)
            if added:
                list.extend(self, added)
                self._bump_epoch()
            return added, bool(added)
        seen = self._seen
        if not seen:
            added = tuple(dict.fromkeys(delta))
            if added:
                seen.update(added)
                list.extend(self, added)
                self._bump_epoch()
            return added, bool(added)
        added_list = [item for item in delta if item not in seen and not seen.add(item)]
        if added_list:
            added = tuple(added_list)
            list.extend(self, added)
            self._bump_epoch()
            return added, True
        return (), False


class PointsToRelation(RelationTable):
    """Monotone points-to lattice map backing ``PointerAnalysisState._env``."""

    def __init__(
        self,
        *,
        name: str = "points_to",
        store: Optional["FactStore"] = None,
        data: Optional[Dict[Any, "PointsToSet"]] = None,
        empty_pts: Optional["PointsToSet"] = None,
        export_in_summary: bool = False,
        hydrate_in_summary: bool = True,
    ) -> None:
        self._init_relation(
            name=name,
            store=store,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self.data: Dict[Any, "PointsToSet"] = data if data is not None else {}
        self.empty_pts = empty_pts
        self._journal: List[Tuple[Any, Optional["PointsToSet"]]] = []
        self._dirty_local_keys: Set[Any] = set()
        self._hydrated: Dict[Any, "PointsToSet"] = {}

    @property
    def needs_write_tracking(self) -> bool:
        return self._track_local or self._track_history or bool(self._subscribers)

    def enable_history_tracking(self) -> None:
        if self._track_history:
            return
        self._track_history = True
        if not self._journal and self.data:
            for key, pts in self.data.items():
                if not pts.is_empty():
                    self._journal.append((key, pts))

    def _current_cursor(self) -> int:
        return len(self._journal)

    def record_write(
        self,
        raw_var: Any,
        new_pts: "PointsToSet",
        old_pts: Optional["PointsToSet"],
        *,
        replace: bool = False,
    ) -> None:
        """Record a mutation already committed to ``self.data``."""
        external = self._in_external_hydrate
        if self._track_local and not external:
            self._dirty_local_keys.add(raw_var)
        diff: Optional["PointsToSet"] = None
        if self._track_history or (not external and self._subscribers):
            if replace or old_pts is None:
                diff = new_pts
            else:
                diff = new_pts - old_pts
        if self._track_history:
            self._journal.append((raw_var, None if replace else diff))
        self._bump_epoch()
        if not external and self._subscribers and diff is not None and not diff.is_empty():
            self.notify_subscribers({raw_var: diff})

    def record_hydrated_baseline(self, key: Any, pts: "PointsToSet") -> None:
        prev = self._hydrated.get(key)
        self._hydrated[key] = pts if prev is None else prev.union(pts)

    def record_hydrated_batch(self, mapping: Dict[Any, "PointsToSet"]) -> None:
        self._hydrated.update(mapping)

    def iter_local_deltas(self, empty_pts: "PointsToSet") -> List[Tuple[Any, "PointsToSet"]]:
        """Yield ``(key, delta_pts)`` for locally modified keys minus hydrated baseline."""
        if not self._dirty_local_keys:
            return []
        env = self.data
        hydrated = self._hydrated
        deltas: List[Tuple[Any, "PointsToSet"]] = []
        for key in self._dirty_local_keys:
            pts = env.get(key)
            if pts is None:
                continue
            prev_pts = hydrated.get(key, empty_pts)
            if pts is prev_pts:
                continue
            delta = pts if prev_pts is empty_pts else (pts - prev_pts)
            if not delta.is_empty():
                deltas.append((key, delta))
        return deltas

    def snapshot_since(self, cursor: int) -> Tuple[Dict[Any, "PointsToSet"], int]:
        if not self._track_history:
            self.enable_history_tracking()
        end = len(self._journal)
        if cursor >= end:
            return {}, end
        merged: Dict[Any, "PointsToSet"] = {}
        for key, delta in self._journal[cursor:end]:
            if delta is None:
                cur = self.data.get(key)
                if cur is not None and not cur.is_empty():
                    merged[key] = cur
            else:
                prev = merged.get(key)
                merged[key] = delta if prev is None else prev.union(delta)
        return merged, end

    def extract_unhydrated(self) -> Dict[Any, "PointsToSet"]:
        if self.empty_pts is None:
            return {k: self.data[k] for k in self._dirty_local_keys if k in self.data}
        return dict(self.iter_local_deltas(self.empty_pts))

    def hydrate(
        self, delta: Any, *, mark_hydrated: bool = False
    ) -> Tuple[Dict[Any, "PointsToSet"], bool]:
        if not delta:
            return {}, False
        added_map: Dict[Any, "PointsToSet"] = {}
        env = self.data
        for key, pts in delta.items():
            if mark_hydrated:
                self.record_hydrated_baseline(key, pts)
            old = env.get(key)
            if old is None:
                if pts.is_empty():
                    continue
                env[key] = pts
                added_map[key] = pts
                if self._track_history:
                    self._journal.append((key, pts))
            else:
                diff = pts - old
                if diff.is_empty():
                    continue
                env[key] = old.union(diff)
                added_map[key] = diff
                if self._track_history:
                    self._journal.append((key, diff))
        if added_map:
            self._bump_epoch()
        return added_map, bool(added_map)


class FactStore:
    """Registry of named monotone relations supporting delta snapshots and hydration."""

    def __init__(
        self,
        *,
        track_local: bool = False,
        track_history: bool = False,
    ) -> None:
        self._relations: Dict[str, RelationTable] = {}
        self._epoch: int = 0
        self._in_external_hydrate: int = 0
        self._track_local: bool = track_local
        self._track_history: bool = track_history

    @property
    def epoch(self) -> int:
        return self._epoch

    def register(self, table: RelationTable) -> RelationTable:
        if not table.name:
            raise ValueError("Registered relation table must have a non-empty name")
        self._relations[table.name] = table
        table._store = self
        if self._track_history:
            table.enable_history_tracking()
        if self._track_local:
            table._track_local = True
        return table

    def __getitem__(self, name: str) -> RelationTable:
        return self._relations[name]

    def get(self, name: str, default: Any = None) -> Any:
        return self._relations.get(name, default)

    def relations(self) -> Dict[str, RelationTable]:
        return dict(self._relations)

    def get_or_create_set(
        self,
        name: str,
        *,
        export_in_summary: bool = True,
        hydrate_in_summary: bool = True,
    ) -> RelationSet:
        existing = self._relations.get(name)
        if existing is not None:
            assert isinstance(existing, RelationSet)
            return existing
        rel = RelationSet(
            name=name,
            store=self,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self._relations[name] = rel
        return rel

    def get_or_create_map(
        self,
        name: str,
        *,
        merge_fn: Optional[Callable[[Any, Any], Tuple[Any, bool]]] = None,
        diff_fn: Optional[Callable[[Any, Any], Any]] = None,
        value_filter: Optional[Callable[[Any], bool]] = None,
        export_in_summary: bool = True,
        hydrate_in_summary: bool = True,
    ) -> RelationMap:
        existing = self._relations.get(name)
        if existing is not None:
            assert isinstance(existing, RelationMap)
            return existing
        rel = RelationMap(
            name=name,
            store=self,
            merge_fn=merge_fn,
            diff_fn=diff_fn,
            value_filter=value_filter,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self._relations[name] = rel
        return rel

    def get_or_create_multimap(
        self,
        name: str,
        *,
        ordered: bool = False,
        export_in_summary: bool = True,
        hydrate_in_summary: bool = True,
    ) -> RelationMultiMap:
        existing = self._relations.get(name)
        if existing is not None:
            assert isinstance(existing, RelationMultiMap)
            return existing
        rel = RelationMultiMap(
            name=name,
            store=self,
            ordered=ordered,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self._relations[name] = rel
        return rel

    def get_or_create_seq(
        self,
        name: str,
        *,
        dedup: bool = False,
        export_in_summary: bool = True,
        hydrate_in_summary: bool = True,
    ) -> RelationSeq:
        existing = self._relations.get(name)
        if existing is not None:
            assert isinstance(existing, RelationSeq)
            return existing
        rel = RelationSeq(
            name=name,
            store=self,
            dedup=dedup,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self._relations[name] = rel
        return rel

    def points_to_relation(
        self,
        name: str = "points_to",
        *,
        data: Optional[Dict[Any, "PointsToSet"]] = None,
        empty_pts: Optional["PointsToSet"] = None,
        export_in_summary: bool = False,
        hydrate_in_summary: bool = True,
    ) -> PointsToRelation:
        existing = self._relations.get(name)
        if existing is not None:
            assert isinstance(existing, PointsToRelation)
            return existing
        rel = PointsToRelation(
            name=name,
            store=self,
            data=data,
            empty_pts=empty_pts,
            export_in_summary=export_in_summary,
            hydrate_in_summary=hydrate_in_summary,
        )
        self._relations[name] = rel
        return rel

    def subscribe(self, name: str, callback: Callable[[Any], None]) -> None:
        self._relations[name].subscribe(callback)

    def cursor(self) -> FactCursor:
        """Capture an epoch cursor across all registered relations."""
        self._track_history = True
        positions: List[Tuple[str, int]] = []
        for name, rel in self._relations.items():
            positions.append((name, rel.cursor()))
        return FactCursor(epoch=self._epoch, positions=tuple(positions))

    def snapshot_delta(
        self,
        cursor: Optional[FactCursor] = None,
        *,
        summary_only: bool = False,
    ) -> Tuple[FactDelta, FactCursor]:
        """Extract per-relation deltas written since ``cursor`` and return the new cursor."""
        self._track_history = True
        pos_map = dict(cursor.positions) if cursor is not None else {}
        if (
            cursor is not None
            and not summary_only
            and cursor.epoch == self._epoch
            and len(pos_map) == len(self._relations)
        ):
            return FactDelta(), cursor
        entries: List[Tuple[str, Any]] = []
        new_positions: List[Tuple[str, int]] = []
        for name, rel in self._relations.items():
            start_pos = pos_map.get(name, 0)
            if summary_only and not rel.export_in_summary:
                new_positions.append((name, rel.cursor()))
                continue
            delta, next_pos = rel.snapshot_since(start_pos)
            new_positions.append((name, next_pos))
            if delta:
                entries.append((name, delta))
        return FactDelta(tuple(entries)), FactCursor(
            epoch=self._epoch, positions=tuple(new_positions)
        )

    def extract_unhydrated(self, *, summary_only: bool = True) -> FactDelta:
        """Extract locally derived facts excluding any hydrated baseline."""
        entries: List[Tuple[str, Any]] = []
        for name, rel in self._relations.items():
            if summary_only and not rel.export_in_summary:
                continue
            delta = rel.extract_unhydrated()
            if delta:
                entries.append((name, delta))
        return FactDelta(tuple(entries))

    def hydrate(
        self,
        delta: FactDelta,
        *,
        mark_hydrated: bool = False,
        summary_mode: bool = False,
        on_hydrate: Optional[Dict[str, Callable[[Any], None]]] = None,
    ) -> Dict[str, Any]:
        """Apply ``delta`` idempotently into registered relations and run reactive hooks."""
        if delta.is_empty:
            return {}
        applied: Dict[str, Any] = {}
        self._in_external_hydrate += 1
        try:
            for name, rel_delta in delta.entries:
                rel = self._relations.get(name)
                if rel is None:
                    continue
                if summary_mode and not rel.hydrate_in_summary:
                    continue
                added, changed = rel.hydrate(rel_delta, mark_hydrated=mark_hydrated)
                if changed and added:
                    applied[name] = added
        finally:
            self._in_external_hydrate -= 1

        if applied:
            for name, added in applied.items():
                rel = self._relations[name]
                rel.notify_subscribers(added)
                if on_hydrate is not None:
                    handler = on_hydrate.get(name)
                    if handler is not None:
                        handler(added)
        return applied
