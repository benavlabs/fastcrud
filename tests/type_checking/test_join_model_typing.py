"""Type checking tests for the join_model and join_schema_to_select parameters.

Run with: uv run mypy tests/type_checking/test_join_model_typing.py --ignore-missing-imports

Regression test for issue #342: get_joined and get_multi_joined must accept a
model class other than the CRUD's own model as join_model, and a schema for
that model as join_schema_to_select.

This file is for static type checking only and is not meant to be executed.
"""

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel
from sqlalchemy import ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from fastcrud import FastCRUD
from fastcrud.types import GetMultiResponseModel


class Base(DeclarativeBase):
    pass


class Tier(Base):
    __tablename__ = "join_typing_tier"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]


class User(Base):
    __tablename__ = "join_typing_user"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
    tier_id: Mapped[int] = mapped_column(ForeignKey("join_typing_tier.id"))


class UserCreate(BaseModel):
    name: str
    tier_id: int


class UserUpdate(BaseModel):
    name: str | None = None


class UserRead(BaseModel):
    id: int
    name: str
    tier_id: int


class TierRead(BaseModel):
    id: int
    name: str


# The class-level select schema is UserRead, so TierRead is a schema for
# another model, as join_schema_to_select usually is.
crud_users = FastCRUD[User, UserCreate, UserUpdate, UserUpdate, BaseModel, UserRead](
    User
)


if TYPE_CHECKING:  # pragma: no cover
    from sqlalchemy.ext.asyncio import AsyncSession

    async def test_get_joined_with_another_model(db: AsyncSession) -> None:
        """get_joined() takes another model class and a schema for it."""
        result = await crud_users.get_joined(
            db=db,
            join_model=Tier,
            join_prefix="tier_",
            schema_to_select=UserRead,
            join_schema_to_select=TierRead,
        )
        reveal: dict[str, Any] | None = result  # noqa: F841

    async def test_get_joined_with_another_model_as_model(db: AsyncSession) -> None:
        """The return type still follows schema_to_select."""
        result = await crud_users.get_joined(
            db=db,
            schema_to_select=UserRead,
            return_as_model=True,
            join_model=Tier,
            join_prefix="tier_",
            join_schema_to_select=TierRead,
        )
        if result is not None:
            reveal: str = result.name  # noqa: F841

    async def test_get_multi_joined_with_another_model(db: AsyncSession) -> None:
        """get_multi_joined() takes another model class and a schema for it."""
        result = await crud_users.get_multi_joined(
            db=db,
            join_model=Tier,
            join_prefix="tier_",
            schema_to_select=UserRead,
            join_schema_to_select=TierRead,
        )
        for row in result["data"]:
            reveal: dict[str, Any] = row  # noqa: F841

    async def test_get_multi_joined_with_another_model_as_model(
        db: AsyncSession,
    ) -> None:
        """The return type still follows schema_to_select."""
        result: GetMultiResponseModel[UserRead] = await crud_users.get_multi_joined(
            db=db,
            schema_to_select=UserRead,
            return_as_model=True,
            join_model=Tier,
            join_prefix="tier_",
            join_schema_to_select=TierRead,
        )
        for item in result["data"]:
            reveal: str = item.name  # noqa: F841
