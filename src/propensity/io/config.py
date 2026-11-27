"""Configuration for Dunnhumby basket, household-day, and label-join loaders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


class LoaderConfigError(ValueError):
    """Raised when loader configuration values are invalid."""


@dataclass(frozen=True, slots=True)
class LoaderConfig:
    """Centralized schema, file naming, and domain taxonomy rules for IO loader."""

    # Source & processed filenames
    transaction_filename: str = "transaction_data.csv"
    product_filename: str = "product.csv"
    baskets_output_filename: str = "baskets_df.parquet"
    household_day_output_filename: str = "household_day_df.parquet"
    demographic_filename: str = "hh_demographic.csv"
    campaign_table_filename: str = "campaign_table.csv"
    campaign_desc_filename: str = "campaign_desc.csv"
    coupon_redempt_filename: str = "coupon_redempt.csv"

    # Raw input column names
    household_col: str = "household_key"
    basket_col: str = "BASKET_ID"
    day_col: str = "DAY"
    store_col: str = "STORE_ID"
    product_col: str = "PRODUCT_ID"
    sales_col: str = "SALES_VALUE"
    quantity_col: str = "QUANTITY"
    coupon_disc_col: str = "COUPON_DISC"
    coupon_match_disc_col: str = "COUPON_MATCH_DISC"
    department_col: str = "DEPARTMENT"
    commodity_col: str = "COMMODITY_DESC"
    sub_commodity_col: str = "SUB_COMMODITY_DESC"
    brand_col: str = "BRAND"
    cutoff_col: str = "cutoff_day"

    # Commercial & taxonomy rules
    min_valid_sales_value: float = 0.0
    discount_threshold: float = 0.0
    private_brand_value: str = "Private"
    gas_line_item_count: int = 1

    perishable_departments: tuple[str, ...] = (
        "PRODUCE",
        "MEAT",
        "MEAT-PCKGD",
        "MEAT-WHSE",
        "PORK",
        "SEAFOOD",
        "SEAFOOD-PCKGD",
        "DELI",
        "DAIRY DELI",
        "DELI/SNACK BAR",
        "PASTRY",
        "GRO BAKERY",
        "SALAD BAR",
        "CHEF SHOPPE",
    )
    gas_departments: tuple[str, ...] = ("KIOSK-GAS",)
    gas_commodities: tuple[str, ...] = ("FUEL",)
    gas_sub_commodities: tuple[str, ...] = ("GASOLINE-REG UNLEADED",)

    # Canonical output schemas
    baskets_columns: tuple[str, ...] = (
        "household_key",
        "BASKET_ID",
        "DAY",
        "STORE_ID",
        "inter_shopping_day_gap",
        "basket_spend",
        "basket_items",
        "n_departments",
        "has_perishable",
        "perishable_spend",
        "private_spend",
        "is_gas_only",
        "used_coupon",
        "coupon_discount",
    )
    household_day_columns: tuple[str, ...] = (
        "household_key",
        "DAY",
        "DEPARTMENT",
    )

    def __post_init__(self) -> None:
        str_fields = (
            self.transaction_filename,
            self.product_filename,
            self.baskets_output_filename,
            self.household_day_output_filename,
            self.household_col,
            self.basket_col,
            self.day_col,
            self.store_col,
            self.product_col,
            self.sales_col,
            self.quantity_col,
            self.coupon_disc_col,
            self.coupon_match_disc_col,
            self.department_col,
            self.commodity_col,
            self.sub_commodity_col,
            self.brand_col,
            self.cutoff_col,
            self.private_brand_value,
        )
        if any(not isinstance(v, str) or not v.strip() for v in str_fields):
            raise LoaderConfigError("Các tên file/cột cấu hình không được rỗng")
        if self.min_valid_sales_value < 0:
            raise LoaderConfigError("min_valid_sales_value phải >= 0")
        if self.gas_line_item_count < 0:
            raise LoaderConfigError("gas_line_item_count phải >= 0")
        if not self.perishable_departments:
            raise LoaderConfigError("perishable_departments không được rỗng")

    @property
    def required_transaction_columns(self) -> tuple[str, ...]:
        """Required columns from transaction_data."""
        return (
            self.household_col,
            self.basket_col,
            self.day_col,
            self.store_col,
            self.product_col,
            self.quantity_col,
            self.sales_col,
        )

    @property
    def required_product_columns(self) -> tuple[str, ...]:
        """Required columns from product catalog."""
        return (
            self.product_col,
            self.department_col,
            self.brand_col,
        )


loader_config: Final = LoaderConfig()
