import os

def modify_labels(
    label_dir,
    output_dir=None,
    class_map=None,     # {旧类别: 新类别}
    delete_classes=None # 要删除的类别列表
):
    """
    label_dir: 原始标签目录
    output_dir: 输出目录（None=覆盖原文件）
    class_map: 类别映射 dict，如 {0:1, 1:2}
    delete_classes: 要删除的类别 list，如 [2,3]
    """

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    else:
        output_dir = label_dir

    for file in os.listdir(label_dir):
        if not file.endswith(".txt"):
            continue

        input_path = os.path.join(label_dir, file)
        output_path = os.path.join(output_dir, file)

        new_lines = []

        with open(input_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()

            if len(parts) < 5:
                continue  # 跳过异常行

            cls = int(parts[0])

            # 删除某些类别
            if delete_classes and cls in delete_classes:
                continue

            # 类别映射
            if class_map and cls in class_map:
                cls = class_map[cls]

            # 重组
            new_line = " ".join([str(cls)] + parts[1:])
            new_lines.append(new_line + "\n")

        with open(output_path, "w") as f:
            f.writelines(new_lines)

    print("✅ 标签修改完成！")
    
modify_labels(
    label_dir="box/train/labels",
    class_map={0: 3}
)