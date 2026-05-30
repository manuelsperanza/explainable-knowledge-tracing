import pandas as pd

from src.data.formatters.pfa import format_df_pfa


def format_df_rpfa(df: pd.DataFrame, ghost_rows_count: int = 5) -> pd.DataFrame:
    df = format_df_pfa(df)
    return _add_ghost_rows(df, ghost_rows_count)


def _add_ghost_rows(df: pd.DataFrame, ghost_rows_count: int) -> pd.DataFrame:
    ghost_orders = list(range(-ghost_rows_count, 0))
    ghost_rows = [
        {"user_id": user, "skill_id": skill, "order": o, "answer": 0}
        for (user, skill), _ in df.groupby(["user_id", "skill_id"])
        for o in ghost_orders
    ]
    ghost_df = pd.DataFrame(ghost_rows)
    return (
        pd.concat([ghost_df, df])
        .sort_values(["user_id", "skill_id", "order"])
        .reset_index(drop=True)
    )
