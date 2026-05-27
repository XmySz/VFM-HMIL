"""
生成基线特征表（Baseline Characteristics Table）
按数据集（Train/Valid/Test1/Test2）和性别（Female/Male）分组
输出格式参照论文标准表格
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ============ 读取数据 ============
df = pd.read_excel(r'D:\Data\Jmszxyy\骨松四分类\Dataset\All\All.xlsx')

# ============ 清洗性别列 ============
sex_map = {
    'male': 'Male', 'male ': 'Male', '男': 'Male',
    'female': 'Female', 'female ': 'Female', '女': 'Female',
}
df['Sex'] = df['性别'].str.strip().map(sex_map)
# 去掉无法映射的行
df = df[df['Sex'].notna()].copy()

# ============ 清洗股骨近端T值（object -> float） ============
df['股骨近端_T值'] = pd.to_numeric(df['股骨近端_T值'], errors='coerce')

# ============ 标签映射为英文（用于表格展示） ============
label_map = {
    '无骨折风险': 'No fracture risk',
    '低骨折风险': 'Low fracture risk',
    '高骨折风险': 'High fracture risk',
    '极高骨折风险': 'Very high fracture risk',
}
df['Label_EN'] = df['新标签'].map(label_map)

# ============ 数据集顺序 ============
split_order = ['Train', 'Valid', 'Test1', 'Test2']
split_display = {
    'Train': 'Training dataset',
    'Valid': 'Validation dataset',
    'Test1': 'Internal test dataset',
    'Test2': 'External test dataset',
}

# ============ 辅助函数 ============
def mean_sd(series):
    """返回 mean ± SD 格式字符串"""
    s = series.dropna()
    if len(s) == 0:
        return '-'
    return f"{s.mean():.2f} ± {s.std():.2f}"

def count_pct(series, total):
    """返回 n (%) 格式字符串"""
    n = len(series)
    pct = n / total * 100 if total > 0 else 0
    return f"{n} ({pct:.2f})"

# ============ 构建表格 ============
rows = []

# 连续变量定义：(显示名称, 列名)
continuous_vars = [
    ('Age (years), mean ± SD', '年龄'),
    ('Height (cm), mean ± SD', '身高'),
    ('Weight (kg), mean ± SD', '体重'),
    ('BMI (kg/m²), mean ± SD', 'BMI'),
    ('T-score, mean ± SD', 'T值'),
    ('  T: L1-L4', '腰1至腰4_T值'),
    ('  T: Femoral neck', '股骨近端_T值'),
    ('  T: Total hip', '全髋_T值'),
    ('BMD (g/cm²), mean ± SD', 'BMD'),
    ('  BMD: L1-L4', '腰1至腰4_BMD(g/cm2)'),
    ('  BMD: Femoral neck', '股骨近端_BMD(g/cm2)'),
    ('  BMD: Total hip', '全髋_BMD(g/cm2)'),
    ('Major osteoporotic fracture probability (%)', '主要骨质疏松骨折概率(%)'),
    ('Hip fracture probability (%)', '髋部骨折概率(%)'),
]

# 分类标签（四分类）
category_labels = ['No fracture risk', 'Low fracture risk', 'High fracture risk', 'Very high fracture risk']

for split in split_order:
    for sex in ['Female', 'Male']:
        sub = df[(df['SplitOld'] == split) & (df['Sex'] == sex)]
        col_name = f"{split_display[split]}\n{sex}"

        # Participants
        row_participants = {'Characteristic': 'Participants', col_name: str(len(sub))}
        # 查找或新增行
        found = False
        for r in rows:
            if r['Characteristic'] == 'Participants':
                r[col_name] = str(len(sub))
                found = True
                break
        if not found:
            rows.append(row_participants)

        # 连续变量
        for display_name, col in continuous_vars:
            val = mean_sd(sub[col])
            found = False
            for r in rows:
                if r['Characteristic'] == display_name:
                    r[col_name] = val
                    found = True
                    break
            if not found:
                rows.append({'Characteristic': display_name, col_name: val})

        # BMD categories 标题行
        cat_title = 'Risk categories, n (%)'
        found = False
        for r in rows:
            if r['Characteristic'] == cat_title:
                r[col_name] = ''
                found = True
                break
        if not found:
            rows.append({'Characteristic': cat_title, col_name: ''})

        # 各分类计数
        total = len(sub)
        for cat in category_labels:
            cat_sub = sub[sub['Label_EN'] == cat]
            val = count_pct(cat_sub, total)
            display = f"  {cat}"
            found = False
            for r in rows:
                if r['Characteristic'] == display:
                    r[col_name] = val
                    found = True
                    break
            if not found:
                rows.append({'Characteristic': display, col_name: val})

# ============ 转为 DataFrame ============
result_df = pd.DataFrame(rows)
# 确保列顺序
col_order = ['Characteristic']
for split in split_order:
    for sex in ['Female', 'Male']:
        col_order.append(f"{split_display[split]}\n{sex}")
result_df = result_df[col_order]

# ============ 输出到 Excel ============
output_path = r'd:\Data\PycharmProjects\Jmzxyy\OsteoporosisFourClassification\baseline_characteristics.xlsx'
with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
    result_df.to_excel(writer, index=False, sheet_name='Baseline')

    # 美化格式
    from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
    ws = writer.sheets['Baseline']

    # 设置列宽
    ws.column_dimensions['A'].width = 45
    for col_letter in ['B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']:
        ws.column_dimensions[col_letter].width = 22

    # 标题行样式
    header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
    header_font = Font(name='Times New Roman', size=10, bold=True, color='FFFFFF')
    thin_border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin'),
    )

    for row in ws.iter_rows(min_row=1, max_row=1):
        for cell in row:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
            cell.border = thin_border

    # 数据行样式
    data_font = Font(name='Times New Roman', size=10)
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        for cell in row:
            cell.font = data_font
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = thin_border
        # Characteristic 列左对齐
        row[0].alignment = Alignment(horizontal='left', vertical='center')

    # 行高
    ws.row_dimensions[1].height = 40
    for i in range(2, ws.max_row + 1):
        ws.row_dimensions[i].height = 20

print("=" * 60)
print("基线特征表已生成！")
print(f"输出路径: {output_path}")
print("=" * 60)

# ============ 同时输出到控制台（文本表格） ============
output_txt = r'd:\Data\PycharmProjects\Jmzxyy\OsteoporosisFourClassification\baseline_characteristics.txt'
with open(output_txt, 'w', encoding='utf-8') as f:
    f.write("Table 1. Demographic Characteristics of the Datasets\n\n")
    f.write(result_df.to_string(index=False))
    f.write('\n')

print(f"\n文本版也已保存: {output_txt}")

# 打印简要统计
print("\n===== 各数据集样本量汇总 =====")
for split in split_order:
    sub = df[df['SplitNew'] == split]
    f_count = len(sub[sub['Sex'] == 'Female'])
    m_count = len(sub[sub['Sex'] == 'Male'])
    print(f"{split_display[split]}: Total={len(sub)}, Female={f_count}, Male={m_count}")
