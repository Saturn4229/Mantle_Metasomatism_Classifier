import pandas as pd
import numpy as np
import joblib
import os
import sys
import PySimpleGUI as sg
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# ================== 配置区（请按你的模型修改）==================
MODEL_FILE = 'ol__S.joblib'                     # 模型文件名
FEATURE_COLUMNS = ['7Li', 'Li(ppm)', 'SiO2', 'Al2O3', 'CaO', 'MgO']   # 原始特征列（用于读取）
OUTPUT_COLUMN_NAME = 'predicted_result'       # 预测结果列名
PROB_COLUMN_0 = '置信度-硅酸盐熔体交代'                   # 预测为类别0的概率列名
PROB_COLUMN_1 = '置信度-碳酸盐熔体交代'                   # 预测为类别1的概率列名
# ===========================================================

# ---------- 获取程序所在目录（兼容打包后）----------
if getattr(sys, 'frozen', False):
    BASE_PATH = os.path.dirname(sys.executable)
else:
    BASE_PATH = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_PATH, MODEL_FILE)

# ---------- 加载模型 ----------
def load_model():
    try:
        model = joblib.load(MODEL_PATH)
        return model
    except Exception as e:
        sg.popup_error(f"模型加载失败：{e}\n请确保 '{MODEL_FILE}' 与本程序在同一目录。")
        return None

# ---------- 预测函数 ----------
def predict_from_csv(csv_path, model, progress_callback=None):
    """
    读取csv，进行特征工程，预测，返回原始dataframe（添加了结果列）和输出文件路径
    """
    # 1. 读取CSV
    try:
        if progress_callback:
            progress_callback("正在读取CSV文件...")
        try:
            data = pd.read_csv(csv_path, encoding='utf-8')
        except UnicodeDecodeError:
            data = pd.read_csv(csv_path, encoding='gbk')
    except Exception as e:
        return None, None, f"读取文件失败：{e}"

    # 2. 检查原始特征列是否存在
    missing = [c for c in FEATURE_COLUMNS if c not in data.columns]
    if missing:
        return None, None, f"缺少必要的特征列：{missing}"

    # 3. 特征工程
    try:
        if progress_callback:
            progress_callback("正在进行特征工程...")
        X_raw = data[FEATURE_COLUMNS].copy()
        # 计算 CaO / Al2O3，避免除零
        X_raw['CaO/Al2O3'] = X_raw['CaO'] / X_raw['Al2O3'].replace(0, np.nan)
        final_features = ['7Li', 'Li(ppm)', 'SiO2', 'Al2O3', 'CaO', 'MgO', 'CaO/Al2O3']
        X = X_raw[final_features]
    except Exception as e:
        return None, None, f"特征工程失败：{e}"

    # 4. 预测
    try:
        if progress_callback:
            progress_callback("正在进行预测...")
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)   # 二分类，返回 (n,2)
        # 输出概率统计信息到 GUI 日志
        if progress_callback:
            progress_callback("\n[调试] 概率统计：")
            progress_callback(f"  类别0概率：最小值={probabilities[:,0].min():.10f}, 最大值={probabilities[:,0].max():.10f}")
            progress_callback(f"  类别1概率：最小值={probabilities[:,1].min():.10f}, 最大值={probabilities[:,1].max():.10f}")
            if (probabilities < 0).any() or (probabilities > 1).any():
                progress_callback("  ⚠️ 警告：发现超出[0,1]范围的置信度！")
            else:
                progress_callback("  ✅ 置信度正常")
        else:
            # 兼容无回调的情况（例如直接运行脚本测试）
            print("\n[调试] 概率统计：")
            print(f"  类别0概率：最小值={probabilities[:,0].min():.10f}, 最大值={probabilities[:,0].max():.10f}")
            print(f"  类别1概率：最小值={probabilities[:,1].min():.10f}, 最大值={probabilities[:,1].max():.10f}")
            if (probabilities < 0).any() or (probabilities > 1).any():
                print("  ⚠️ 警告：发现超出[0,1]范围的置信度！")
            else:
                print("  ✅ 置信度正常")
    except Exception as e:
        return None, None, f"预测失败：{e}"

    # 5. 添加结果列
    data[OUTPUT_COLUMN_NAME] = predictions
    data[PROB_COLUMN_0] = probabilities[:, 0]
    data[PROB_COLUMN_1] = probabilities[:, 1]

    # 6. 生成输出文件名
    base_name = os.path.splitext(csv_path)[0]
    output_dir = os.path.dirname(csv_path)
    output_file = os.path.join(output_dir, "predict_results.csv")

    # 7. 保存结果
    try:
        data.to_csv(output_file, index=False, encoding='utf-8-sig')
        try:
            img_file = os.path.splitext(output_file)[0] + "_pic.png"
            if 'Sample name' in data.columns:
                sample_names = data['Sample name'].astype(str)
            else:
                sample_names = [f"样本{i+1}" for i in range(len(data))]
            
            table_data = []
            for i in range(len(data)):
                pred = data[OUTPUT_COLUMN_NAME].iloc[i]
                pred_label = "Silicate" if pred == 0 else "Carbonate"
                prob0 = data[PROB_COLUMN_0].iloc[i]
                prob1 = data[PROB_COLUMN_1].iloc[i]
                table_data.append([sample_names[i], f"{pred} ({pred_label})", f"{prob0:.4f}", f"{prob1:.4f}"])
            
            plt.rcParams['font.sans-serif'] = ['SimHei']        # 指定默认字体为黑体
            plt.rcParams['axes.unicode_minus'] = False          # 解决负号显示异常
            fig, ax = plt.subplots(figsize=(8, max(3, len(table_data)*0.4)))
            ax.axis('off')
            table = ax.table(cellText=table_data,
                             colLabels=["Sample Name", "Predicted Result", "Probability(0)", "Probability(1)"],
                             loc='center', cellLoc='center',
                             bbox=[0, 0, 1, 0.95])
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1.2, 1.5)
            # 表头样式
            for (i, j), cell in table.get_celld().items():
                if i == 0:
                    cell.set_facecolor('#40466e')
                    cell.set_text_props(weight='bold', color='white')
                else:
                    cell.set_facecolor('#f2f2f2' if i%2==0 else 'white')
            plt.title("预测结果明细表", fontsize=14, y=0.98)
            plt.savefig(img_file, dpi=150, bbox_inches='tight')
            plt.close()
            # 这里 log 函数如果不在作用域内，可以改用 print 或直接调用外部传入的 progress 回调
            # 因为 predict_from_csv 原本没有 log 参数，可以简单 print，不影响主程序
            print(f"图片表格已保存至：{img_file}")
        except Exception as e_img:
            print(f"生成图片表格失败：{e_img}")
        # ----- 结束生成图片表格 -----
        
        return data, output_file, None
    except Exception as e:
        return None, None, f"保存结果失败：{e}"

    return data, output_file, None

# ---------- GUI 布局 ----------
def main_gui():
    # 设置主题（可选，有几十种，如 'DarkBlue3', 'LightGreen', 'SystemDefault'）
    sg.theme('DarkGreen5')

    # 定义布局
    layout = [
        [sg.Text("地幔熔体交代作用区分工具", font=("微软雅黑", 16), justification="center", expand_x=True)],
        [sg.HorizontalSeparator()],
        [sg.Text("注意：输入数据应来自地幔捕虏体橄榄石，包含'7Li', 'Li(ppm)', 'SiO2', 'Al2O3', 'CaO', 'MgO'数据列",font=("微软雅黑", 10))],
        [sg.Text("请选择要预测的CSV文件：", font=("微软雅黑", 10))],
        [sg.Input(key="-FILE-", enable_events=True, expand_x=True), sg.FileBrowse(file_types=(("CSV文件", "*.csv"),))],
        [sg.Button("开始预测", key="-PREDICT-", disabled=True, size=(20, 1), pad=((0,20), (10,10)))],
        [sg.HorizontalSeparator()],
        [sg.Text("预测日志：", font=("微软雅黑", 10))],
        [sg.Multiline(size=(80, 10), key="-LOG-", autoscroll=True, disabled=True, expand_x=True, expand_y=True)],
        [sg.HorizontalSeparator()],
        [sg.Button("清空日志", key="-CLEAR-"), sg.Button("退出", key="-EXIT-")]
    ]

    # 创建窗口
    window = sg.Window("Mantle_Metasomatism_Classifier", layout, resizable=True, finalize=True, size=(800, 500))

    # 加载模型（一次，全局）
    model = load_model()
    if model is None:
        window.close()
        return

    # 日志输出函数
    def log(msg):
        window["-LOG-"].print(msg)
        window.refresh()

    # 事件循环
    while True:
        event, values = window.read()
        if event in (sg.WIN_CLOSED, "-EXIT-"):
            break

        # 当选择了文件，启用预测按钮
        if event == "-FILE-":
            if values["-FILE-"] and os.path.exists(values["-FILE-"]):
                window["-PREDICT-"].update(disabled=False)
            else:
                window["-PREDICT-"].update(disabled=True)

        # 点击预测按钮
        if event == "-PREDICT-":
            csv_path = values["-FILE-"]
            if not csv_path or not os.path.exists(csv_path):
                sg.popup_error("请先选择一个有效的CSV文件！")
                continue

            # 禁用按钮，防止重复点击
            window["-PREDICT-"].update(disabled=True)
            window["-CLEAR-"].update(disabled=True)
            log("="*50)
            log(f"开始处理文件：{csv_path}")

            # 定义一个进度回调（这里简单用日志输出）
            def progress(msg):
                log(msg)

            # 调用预测函数
            data, out_file, error = predict_from_csv(csv_path, model, progress)

            if error:
                log(f"❌ 错误：{error}")
                sg.popup_error(f"预测失败！\n{error}")
            else:
                log(f"✅ 预测成功！")
                log(f"结果已保存至：{out_file}")
                # 显示前几行概览
                if data is not None:
                    log(f"共处理 {len(data)} 条数据")
                    log(f"结果说明：0-硅酸盐熔体交代，1-碳酸盐熔体交代")
                    log(f"预测结果分布：\n{data[OUTPUT_COLUMN_NAME].value_counts().to_string()}")
                sg.popup_ok(f"预测完成！\n结果已保存到：{out_file}", title="完成")

            # 恢复按钮
            window["-PREDICT-"].update(disabled=False)
            window["-CLEAR-"].update(disabled=False)
            log("="*50)

        if event == "-CLEAR-":
            window["-LOG-"].update("")
            log("日志已清空")

    window.close()

if __name__ == "__main__":
    main_gui()