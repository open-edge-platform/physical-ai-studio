"""The live runtime sessions of this API process, and the resources they hold.

In memory: a session lives and dies with its websocket in this process, so
nothing outlives a restart. The device lock (``claim_robot``) already keeps two
holders off one robot; the registry names the holder, so a form, a delete or
another session gets a ``device_in_use`` error that says which session to close.
Export leases also exclude file removal while a model is loading, loaded, or unloading.
"""

from __future__ import annotations

import asyncio
import contextlib
from contextlib import contextmanager
from typing import TYPE_CHECKING

from exceptions import DeviceInUseError, ResourceInUseError, ResourceType
from runtime_session.dataset import sessions_recording_into

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from uuid import UUID

    from runtime_session.session import RuntimeSession


class RuntimeSessionRegistry:
    def __init__(self) -> None:
        self._sessions: dict[str, RuntimeSession] = {}
        self._robots: dict[UUID, RuntimeSession] = {}
        self._simulations: dict[str, RuntimeSession] = {}
        """Simulations by the transport name they publish their robot under, and the session driving each."""
        self._watchers: set[asyncio.Queue[None]] = set()
        self._model_exports: dict[tuple[UUID, str | None, str, str], int] = {}
        self._export_deletions: set[tuple[UUID, str | None, str | None, str | None]] = set()

    def add(self, session: RuntimeSession) -> None:
        self._sessions[session.id] = session
        self.changed()

    def remove(self, session: RuntimeSession) -> None:
        self._sessions.pop(session.id, None)
        self.release_robots(session)
        self.changed()

    @contextmanager
    def watch(self) -> Iterator[asyncio.Queue[None]]:
        """A queue that gets an item whenever the session list may have changed; bursts coalesce."""
        changes: asyncio.Queue[None] = asyncio.Queue(maxsize=1)
        self._watchers.add(changes)
        try:
            yield changes
        finally:
            self._watchers.discard(changes)

    def changed(self) -> None:
        """Wake the watchers. Call when a session's listing changed (loaded or unloaded something)."""
        for changes in self._watchers:
            if changes.empty():
                changes.put_nowait(None)

    def get(self, session_id: str) -> RuntimeSession | None:
        return self._sessions.get(session_id)

    def sessions(self) -> list[RuntimeSession]:
        return list(self._sessions.values())

    @contextmanager
    def reading_model_export(
        self,
        model_id: UUID,
        backend: str,
        variant: str = "original",
        *,
        checkpoint_id: str | None = None,
    ) -> Iterator[None]:
        """Keep an export available throughout loading, inference, and teardown."""
        if any(
            mid == model_id
            and ckpt == checkpoint_id
            and (name is None or name == backend)
            and (scope is None or scope == variant)
            for mid, ckpt, name, scope in self._export_deletions
        ):
            raise ResourceInUseError(
                ResourceType.MODEL, model_id, "This export is being removed. Try loading it again later."
            )
        key = (model_id, checkpoint_id, backend, variant)
        self._model_exports[key] = self._model_exports.get(key, 0) + 1
        try:
            yield
        finally:
            self._model_exports[key] -= 1
            if self._model_exports[key] == 0:
                del self._model_exports[key]

    @contextmanager
    def deleting_model_export(
        self,
        model_id: UUID,
        backend: str | None = None,
        variant: str | None = None,
        *,
        checkpoint_id: str | None = None,
    ) -> Iterator[None]:
        """Exclude inference readers and overlapping removals while deleting export or checkpoint files."""
        readers = any(
            mid == model_id
            and ckpt == checkpoint_id
            and (backend is None or name == backend)
            and (variant is None or scope == variant)
            for mid, ckpt, name, scope in self._model_exports
        )
        deleting = any(
            mid == model_id
            and ckpt == checkpoint_id
            and (backend is None or name is None or name == backend)
            and (variant is None or scope is None or scope == variant)
            for mid, ckpt, name, scope in self._export_deletions
        )
        if readers or deleting:
            raise ResourceInUseError(
                ResourceType.MODEL,
                model_id,
                "This export is in use. Unload the model or wait for the current removal to finish.",
            )
        key = (model_id, checkpoint_id, backend, variant)
        self._export_deletions.add(key)
        try:
            yield
        finally:
            self._export_deletions.remove(key)

    def claim_robots(self, session: RuntimeSession, robots: dict[UUID, str]) -> None:
        """Claim every robot (id to display name) for ``session``, or none of them.

        Raises:
            DeviceInUseError: Another session holds one of them.
        """
        for robot_id, name in robots.items():
            holder = self._robots.get(robot_id)
            if holder is not None and holder is not session:
                raise DeviceInUseError(device=f"Robot {name!r}", holder=holder.label)
        for robot_id in robots:
            self._robots[robot_id] = session

    def release_robots(self, session: RuntimeSession) -> None:
        for robot_id in [robot_id for robot_id, holder in self._robots.items() if holder is session]:
            del self._robots[robot_id]
        for owner in [owner for owner, holder in self._simulations.items() if holder is session]:
            del self._simulations[owner]

    def claim_simulation(self, session: RuntimeSession, owner_name: str, robot_name: str) -> None:
        """Claim the simulation that publishes its robot under *owner_name* for ``session``.

        A robot row is not the simulation: two rows can point at one simulation, by its transport
        name. Only one session may drive it, whichever row it loaded. Released with the robots.

        Raises:
            DeviceInUseError: Another session drives that simulation, through any robot row.
        """
        holder = self._simulations.get(owner_name)
        if holder is not None and holder is not session:
            raise DeviceInUseError(device=f"The simulation {owner_name!r} of robot {robot_name!r}", holder=holder.label)
        self._simulations[owner_name] = session

    def holder_of_robot(self, robot_id: UUID) -> RuntimeSession | None:
        return self._robots.get(robot_id)

    def require_robot_free(self, robot_id: UUID, name: str) -> None:
        """Raises ``DeviceInUseError`` when a session holds the robot."""
        if (holder := self._robots.get(robot_id)) is not None:
            raise DeviceInUseError(device=f"Robot {name!r}", holder=holder.label)

    def holder_of_dataset(self, dataset_id: UUID) -> str | None:
        """How to name the session that has ``dataset_id`` open, or ``None``.

        A recording copies the dataset when it opens and copies it back when it closes, so a session counts
        from before its worker starts until the copy-back is done, also while the session itself is closing.
        """
        for session_id in sessions_recording_into(dataset_id):
            session = self._sessions.get(session_id)
            return session.label if session is not None else "a runtime session that is closing"
        return None

    async def until_closed(self, within: float, *, holding: Iterable[UUID] | None = None) -> None:
        """Wait for every session that is closing to let go of its devices; give up after ``within`` seconds.

        A page that opens a session usually just closed one on the same devices, which
        takes a moment to disconnect them. With ``holding``, wait only for the closing sessions
        that hold one of those robots.
        """
        sessions = self.sessions()
        if holding is not None:
            holders = {id(holder) for robot_id in holding if (holder := self._robots.get(robot_id)) is not None}
            sessions = [session for session in sessions if id(session) in holders]
        closing = [session.finished.wait() for session in sessions if session.closed.is_set()]
        if closing:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.gather(*closing), within)

    async def close_all(self) -> None:
        await asyncio.gather(*(session.stop() for session in self.sessions()))
