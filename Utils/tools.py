import os
import cv2
import numpy as np


def cv_imread(file_path, flags=cv2.IMREAD_GRAYSCALE):
    """支持中文路径的图片读取函数"""
    try:
        # 使用 numpy 从文件读取二进制数据，再解码
        img_data = np.fromfile(file_path, dtype=np.uint8)
        if img_data.size == 0:
            return None
        return cv2.imdecode(img_data, flags)
    except Exception as e:
        print(f"读取文件出错 {file_path}: {e}")
        return None


def cv_imwrite(file_path, img):
    """支持中文路径的图片保存函数"""
    try:
        # 获取文件后缀名 (例如 '.png')
        ext = os.path.splitext(file_path)[1]
        if not ext:
            ext = '.png'
        # 在内存中编码，再用 numpy 写入文件
        is_success, im_buf_arr = cv2.imencode(ext, img)
        if is_success:
            im_buf_arr.tofile(file_path)
            return True
        return False
    except Exception as e:
        print(f"保存文件出错 {file_path}: {e}")
        return False
