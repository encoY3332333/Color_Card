@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo    取色卡 Color Card  AI 版  一键启动
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 没有检测到 python 命令。
    echo 请先安装 Python 3.9 及以上版本，安装时务必勾选 "Add Python to PATH"。
    echo 下载地址：https://www.python.org/downloads/windows/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 首次运行，正在创建虚拟环境 .venv ...
    python -m venv .venv
    if errorlevel 1 goto fail
    echo [2/3] 正在升级 pip ...
    .venv\Scripts\python.exe -m pip install -q --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
    echo [3/3] 正在安装依赖（约 100MB，国内镜像，请耐心等待）...
    .venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 goto fail
    echo.
    echo 依赖安装完成。
) else (
    echo 依赖已就绪，直接启动。
)

echo 正在启动取色卡 ...
.venv\Scripts\python.exe main.py
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo [失败] 启动过程中出现错误，请把上方最后几行报错截图反馈。
pause
exit /b 1
