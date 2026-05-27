import pandas as pd
import requests
import json
import time
from tqdm import tqdm

# ==============================================================================
# 1. 配置项: 请在这里修改
# ==============================================================================
# 输入的Excel文件路径
INPUT_EXCEL_FILE = r'D:\Data\Jmszxyy\骨松四分类\Dataset\广州市第二人民医院\广州市第二人民医院.xlsx'

# 处理后要保存的新文件名
OUTPUT_EXCEL_FILE = r'D:\Data\Jmszxyy\骨松四分类\Dataset\广州市第二人民医院\广州市第二人民医院_1.xlsx'

# 默认的国家ID (2是中国)
DEFAULT_COUNTRY_ID = 2


# ==============================================================================
# 2. 核心API请求逻辑 (基本保持你原有的代码，封装成一个函数)
# ==============================================================================
def fetch_frax_data(payload):
    """根据给定的payload，向FRAX API发送请求并返回结果。"""

    url = "https://www.fraxplus.org/api/v1/frax"
    headers = {
        'Content-Type': 'application/json',
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36',
        'Accept': 'application/json, text/plain, */*',
        'Origin': 'https://www.fraxplus.org',
        'Referer': 'https://www.fraxplus.org/zh-Hans/calculation-tool',
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=10)
        response.raise_for_status()  # 如果请求失败, 会在这里抛出异常

        result_data = response.json()

        # 精确提取需要的值
        frax_score = result_data.get('fraxScore', {})
        mof_probability = frax_score.get('mof', {}).get('raw')
        hip_probability = frax_score.get('hip', {}).get('raw')

        return mof_probability, hip_probability

    except requests.exceptions.RequestException as e:
        # 如果单次请求失败，打印错误信息并返回None
        print(f"  - 请求失败，错误: {e}")
        return None, None


# ==============================================================================
# 3. 主程序: 读取表格，循环处理
# ==============================================================================
if __name__ == "__main__":
    # 读入Excel文件
    try:
        df = pd.read_excel(INPUT_EXCEL_FILE)
        print(f"成功读取文件 '{INPUT_EXCEL_FILE}'，共 {len(df)} 条记录。")
    except FileNotFoundError:
        print(f"错误: 文件 '{INPUT_EXCEL_FILE}' 未找到。请检查文件名和路径。")
        exit()

    # 创建两个新列表，用于存放每一行的计算结果
    mof_list = []
    hip_list = []

    print("开始处理数据...")
    # 循环处理DataFrame的每一行，并显示进度条
    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="计算进度"):
        # 从表格的当前行构建 payload
        # 请确保你的Excel列名与这里的 '姓名', '年龄' 等完全一致
        payload = {
            "country": DEFAULT_COUNTRY_ID,
            "age": str(row['年龄']),
            "sex": 'M' if row['性别'] == '男' else 'F',
            "bmi": {
                "weight": str(row['体重']),
                "height": str(row['身高']),
                "units": "metric"
            },
            "femoralNeckBMD": {
                "scanningEquipment": 1,
                "value": str(row['BMD']),
                "unit": "g/cm2"
            },
            # 以下为其他风险因素，如果你的表格里没有，我们统一设为 "否" (False)
            "previousFracture": False,
            "parentFracturedHip": False,
            "smoking": False,
            "glucocorticoids": False,
            "rheumatoidArthritis": False,
            "secondaryOsteoporosis": False,
            "alcohol": False,
            "continent": "1",
            "location": ""
        }

        # 调用函数发送请求
        mof, hip = fetch_frax_data(payload)

        # 将结果添加到列表中
        mof_list.append(mof)
        hip_list.append(hip)

        # 友好地暂停一下，避免请求频率过高
        time.sleep(12)

    # 循环结束后，将结果列表作为新列添加到DataFrame
    df['主要骨质疏松骨折概率(%)'] = mof_list
    df['髋部骨折概率(%)'] = hip_list

    # 保存到新的Excel文件
    try:
        df.to_excel(OUTPUT_EXCEL_FILE, index=False)
        print(f"\n处理完成！结果已成功保存到文件: '{OUTPUT_EXCEL_FILE}'")
    except Exception as e:
        print(f"\n保存文件时出错: {e}")
    