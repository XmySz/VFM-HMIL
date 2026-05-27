import pydicom

# 替换为您的一张 DICOM 图片的路径
dicom_path = r"D:\Data\Jmszxyy\骨松四分类\材料\多中心扫描仪参数表\广州市第二人民医院\exam\CSUSRCOD\3EHTTCQA\I1000000"

# 读取文件
ds = pydicom.dcmread(dicom_path)

# 提取参数（使用 .get() 可以防止如果某个文件缺这个标签而报错）
manufacturer = ds.get((0x0008, 0x0070), "Unknown").value
model = ds.get((0x0008, 0x1090), "Unknown").value
kvp = ds.get((0x0018, 0x0060), "Unknown").value

# 像素间距通常是一个包含两个浮点数的列表 [x, y]，比如 [0.139, 0.139]
pixel_spacing = ds.get((0x0028, 0x0030), None)
if pixel_spacing is None:
    # 如果没找到，去尝试找 Imager Pixel Spacing
    pixel_spacing = ds.get((0x0018, 0x1164), "Unknown")
    if pixel_spacing != "Unknown":
        pixel_spacing = pixel_spacing.value
else:
    pixel_spacing = pixel_spacing.value

print(f"厂商: {manufacturer}")
print(f"型号: {model}")
print(f"kVp: {kvp}")
print(f"像素间距: {pixel_spacing}")