"""Exercise secret management with either Jupyter ContentsManager API."""

import asyncio
import os
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from jupyter_server.services.contents.filemanager import (
    AsyncFileContentsManager,
    FileContentsManager,
)
from traitlets.config import LoggingConfigurable

from ..secrets_manager import EnvSecretsManager


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contents_manager_class",
    [FileContentsManager, AsyncFileContentsManager],
    ids=["sync", "async"],
)
async def test_watch_and_update_with_contents_manager(
    tmp_path, contents_manager_class
):
    # Use real file contents managers but no running server or user secrets.
    contents_manager = contents_manager_class(
        root_dir=str(tmp_path), allow_hidden=True
    )
    parent = LoggingConfigurable()
    parent.serverapp = SimpleNamespace(contents_manager=contents_manager)
    parent.event_loop = asyncio.get_running_loop()

    dotenv_path = tmp_path / ".env"
    gitignore_path = tmp_path / ".gitignore"
    key = "JAI_TEST_CONTENTS_MANAGER_KEY"
    dotenv_path.write_text(f'{key}="initial"\n')
    gitignore_path.write_text("data/\n")

    async def wait_for_watch():
        while (
            os.environ.get(key) != "initial"
            or ".env" not in gitignore_path.read_text().splitlines()
        ):
            await asyncio.sleep(0.05)

    with patch.dict(os.environ):
        os.environ.pop(key, None)
        manager = EnvSecretsManager(parent=parent)
        try:
            await asyncio.wait_for(wait_for_watch(), timeout=8)
            assert "data/" in gitignore_path.read_text().splitlines()
            assert key in manager.list_secrets().editable_secrets

            await manager.update_secrets({key: "updated"})
            assert key in manager.list_secrets().editable_secrets
            assert dotenv_path.read_text().strip() == f'{key}="updated"'
            assert os.environ[key] == "updated"

            await manager.update_secrets({key: None})
            assert key not in manager.list_secrets().editable_secrets
            assert key not in os.environ
        finally:
            manager.stop()
            with suppress(asyncio.CancelledError):
                await manager._watch_dotenv_task
