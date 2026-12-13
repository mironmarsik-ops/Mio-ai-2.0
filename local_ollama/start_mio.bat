@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === MIO.AI + Ollama ===
echo Проверяю Python...
py --version
if errorlevel 1 (
  echo.
  echo Python не найден. Установи Python 3.11 или новее с https://www.python.org/downloads/
  echo При установке включи Add Python to PATH.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Создаю виртуальное окружение...
  py -m venv .venv
)
echo Устанавливаю необходимые библиотеки...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Не удалось установить Flask. Проверь подключение к интернету.
  pause
  exit /b 1
)
echo.
echo Запускаю MIO.AI. Не закрывай это окно, пока пользуешься чатом.
".venv\Scripts\python.exe" server.py
echo.
echo Сервер остановлен.
pause
