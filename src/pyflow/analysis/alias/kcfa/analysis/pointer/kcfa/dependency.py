"""Generic monotone dependencies between derived semantic facts.

Semantic layers often need to reconsider a conclusion when one of several
points-to sources grows.  Encoding each case as a bespoke constraint makes it
easy to accidentally implement one-shot behavior.  This module provides a
small keyed subscription engine: source growth schedules a callback once, and
the solver executes callbacks as ordinary fixpoint work.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Hashable, Iterable


@dataclass(frozen=True)
class Dependency:
    key: Hashable
    sources: FrozenSet[Hashable]
    callback: Callable[[], None]


class DependencyManager:
    """Deduplicated source-growth subscriptions owned by one analysis."""

    def __init__(self) -> None:
        self._dependencies: Dict[Hashable, Dependency] = {}
        self._by_source = defaultdict(set)
        self._once_callbacks: Dict[Hashable, Callable[[], None]] = {}
        self._once_by_source: Dict[Hashable, set[Hashable]] = defaultdict(set)
        self._once_sources: Dict[Hashable, FrozenSet[Hashable]] = {}
        self._fired_once_keys: set[Hashable] = set()
        self._pending = deque()
        self._pending_keys = set()

    def subscribe(
        self,
        key: Hashable,
        sources: Iterable[Hashable],
        callback: Callable[[], None],
        *,
        run_initial: bool = False,
    ) -> bool:
        """Register ``callback`` and return whether the key was new."""
        if key in self._dependencies:
            return False
        dependency = Dependency(key, frozenset(sources), callback)
        self._dependencies[key] = dependency
        for source in dependency.sources:
            self._by_source[source].add(key)
        if run_initial:
            self._schedule(key)
        return True

    def add_sources(
        self,
        key: Hashable,
        sources: Iterable[Hashable],
        *,
        schedule: bool = False,
    ) -> bool:
        """Attach additional sources to an existing dependency."""
        dependency = self._dependencies.get(key)
        if dependency is None:
            return False
        extra = frozenset(sources) - dependency.sources
        if extra:
            self._dependencies[key] = Dependency(
                key,
                dependency.sources | extra,
                dependency.callback,
            )
            for source in extra:
                self._by_source[source].add(key)
        if schedule:
            self._schedule(key)
        return bool(extra)

    def subscribe_once_nonempty(
        self,
        key: Hashable,
        sources: Iterable[Hashable],
        callback: Callable[[], None],
        *,
        already_nonempty: bool = False,
    ) -> bool:
        """Register a one-shot callback fired once any source becomes non-empty.

        Unlike :meth:`subscribe`, the source registration is removed as soon as
        the trigger fires so subsequent growth on the same source incurs zero
        subscription or callback overhead.
        """
        if key in self._once_callbacks or key in self._fired_once_keys or key in self._dependencies:
            return False
        if already_nonempty:
            self._fired_once_keys.add(key)
            self._once_callbacks[key] = callback
            self._schedule(key)
            return True
        src_set = frozenset(sources)
        if not src_set:
            return False
        self._once_callbacks[key] = callback
        self._once_sources[key] = src_set
        for source in src_set:
            self._once_by_source[source].add(key)
        return True

    def notify_growth(self, source: Hashable) -> None:
        for key in self._by_source.get(source, ()):
            self._schedule(key)
        once_keys = self._once_by_source.pop(source, None)
        if once_keys:
            for key in once_keys:
                src_set = self._once_sources.pop(key, ())
                for other_src in src_set:
                    if other_src == source:
                        continue
                    bucket = self._once_by_source.get(other_src)
                    if bucket is not None:
                        bucket.discard(key)
                        if not bucket:
                            del self._once_by_source[other_src]
                self._fired_once_keys.add(key)
                self._schedule(key)

    def _schedule(self, key: Hashable) -> None:
        if key in self._pending_keys:
            return
        self._pending_keys.add(key)
        self._pending.append(key)

    def has_pending(self) -> bool:
        return bool(self._pending)

    def run_next(self) -> None:
        key = self._pending.popleft()
        self._pending_keys.remove(key)
        once_cb = self._once_callbacks.pop(key, None)
        if once_cb is not None:
            once_cb()
            return
        self._dependencies[key].callback()

    def __len__(self) -> int:
        return len(self._dependencies) + len(self._once_callbacks)
