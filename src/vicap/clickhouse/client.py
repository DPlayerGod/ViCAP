from __future__ import annotations

import clickhouse_connect

from vicap.config import ClickHouseConfig


def get_clickhouse_client(config: ClickHouseConfig | None = None, **kwargs):
    """``kwargs`` chuyển thẳng cho ``clickhouse_connect.get_client`` (vd ``autogenerate_session_id=False``)."""
    config = config or ClickHouseConfig()
    return clickhouse_connect.get_client(
        host=config.host,
        port=config.port,
        username=config.username,
        password=config.password,
        database=config.database,
        secure=config.secure,
        **kwargs,
    )
