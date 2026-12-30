@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ================================================
echo    取色卡 Color Card  兼容版启动（PySide6 6.8.3）
echo    适用于：报 DLL load failed while importing QtCore
echo ================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 没有检测到 python 命令，请先安装 Python 3.10~3.12 并勾选 Add to PATH。
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 创建虚拟环境 ...
    python -m venv .venv
    if errorlevel 1 goto fail
)

echo [2/3] 安装兼容版依赖（会替换现有的 PySide6）...
.venv\Scripts\python.exe -m pip install -q --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
.venv\Scripts\python.exe -m pip install --force-reinstall -r requirements-win10.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 goto fail

echo [3/3] 自检 QtCore 能否加载 ...
.venv\Scripts\python.exe -c "from PySide6 import QtCore; print('QtCore OK ->', QtCore.__version__)"
if errorlevel 1 goto fail

echo 正在启动取色卡 ...
.venv\Scripts\python.exe main.py
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo [失败] 仍然无法加载 Qt。请按顺序排查：
echo   1) 安装 VC++ 2015-2022 运行库 x64：https://aka.ms/vs/17/release/vc_redist.x64.exe
echo   2) 命令 winver 查看系统版本，Qt6 需要 Windows 10 1809 及以上
echo   3) 关闭杀毒软件后重试，或删掉 .venv 再运行本脚本
pause
exit /b 1
