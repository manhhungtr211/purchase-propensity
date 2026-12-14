# coding=utf-8
"""Plot distribution of a categorical column."""
import pandas as pd

from ._common import DatasetError, _axes, _check_column, _title


def plot_category_distribution(
    df: pd.DataFrame,
    column: str,
    top_k=10,
    other_label='Other',
    dropna=True,
    chart_type='bar',
    **params,
):
    """Vẽ biểu đồ phân phối tần suất của cột phân loại (Top K + Other) kèm số lượng và tỷ lệ %.

    Parameters:
        df: DataFrame
            Dữ liệu đầu vào
        column: str
            Tên cột phân loại
        top_k: int
            Số lượng category nhiều nhất được giữ lại (>= 1); phần còn lại gộp vào nhóm other_label.
            Nếu top_k = None thì hiển thị toàn bộ categories.
        other_label: str
            Tên nhãn của nhóm gộp phần còn lại. Mặc định 'Other'
        dropna: bool
            True (mặc định): bỏ giá trị thiếu, phần trăm tính trên số dòng không thiếu.
            False: giá trị thiếu hiện thành category 'nan', phần trăm tính trên tổng số dòng.
        chart_type: str
            Loại biểu đồ: 'bar' (mặc định, cột ngang) hoặc 'pie' (biểu đồ tròn).
            (Cũng hỗ trợ truyền qua từ khóa `type='pie'`.)
        **params:
            figsize: Kích thước figure (w, h). Mặc định (12, 6) cho bar và (8, 6) cho pie
            color / colors: Màu của các thanh bar hoặc các lát pie
            ax: Axes có sẵn để vẽ (khi đó không dùng figsize)
            title: None = tự động, "" = không tiêu đề
    Returns:
        figure: Figure
        table: DataFrame (category, count, percentage)
    """
    _check_column(df, column)
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
        raise DatasetError(f"top_k phải là số nguyên >= 1 hoặc None, nhận {top_k!r}.")

    mode = params.pop('type', chart_type)
    if mode not in ('bar', 'pie'):
        raise DatasetError(f"chart_type phải là 'bar' hoặc 'pie', nhận {mode!r}.")

    counts = df[column].value_counts(dropna=dropna)
    if top_k is not None and len(counts) > top_k:
        other = counts.iloc[top_k:].sum()
        counts = pd.concat([counts.iloc[:top_k], pd.Series({other_label: other})])
    table = pd.DataFrame({'category': [str(x) for x in counts.index], 'count': counts.values})
    table['percentage'] = table['count'] / table['count'].sum() * 100 if len(table) else []

    if mode == 'bar':
        figure, ax, _ = _axes(params, (12, 6))
        bars = ax.barh(table['category'], table['count'], color=params.get('color', None))
        ax.invert_yaxis()  # Category nhiều nhất ở trên cùng
        ax.bar_label(bars, labels=[f'{c:,} ({p:.1f}%)' for c, p in zip(table['count'], table['percentage'])], padding=3)
        ax.set_xlabel('Count')
        ax.set_title(_title(params, f'Distribution of {column}'))
        ax.margins(x=0.15)
    else:
        figure, ax, _ = _axes(params, (8, 6))
        if len(table) > 0:
            pie_colors = params.get('colors', params.get('color', None))
            wedges, _, _ = ax.pie(
                table['count'],
                labels=None,
                autopct=lambda pct: f'{pct:.1f}%' if pct >= 3.0 else '',
                startangle=90,
                counterclock=False,
                colors=pie_colors,
                wedgeprops={'edgecolor': 'white', 'linewidth': 1.2},
            )
            legend_labels = [
                f'{cat}: {c:,} ({p:.1f}%)'
                for cat, c, p in zip(table['category'], table['count'], table['percentage'])
            ]
            ax.legend(
                wedges,
                legend_labels,
                title=column,
                loc='center left',
                bbox_to_anchor=(1.0, 0.5),
                frameon=False,
            )
        ax.set_aspect('equal')
        ax.set_title(_title(params, f'Distribution of {column}'))

    return figure, table
