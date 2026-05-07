# CV Homework A3

图像特征检测与匹配课程演示应用，包含边缘检测、特征点检测、图像匹配和全景拼接可视化。

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud 部署

部署入口文件选择：

```text
app.py
```

项目依赖由 `requirements.txt` 安装。应用主体为 `index.html`，由 Streamlit 入口嵌入展示。

## 说明

全景拼接模块使用平移估计和融合方式完成稳定演示，适合课程展示。真实拍摄图像在拼接边界处可能出现轻微错位或接缝，这是由视差、拍摄角度和曝光差异导致的正常现象。
