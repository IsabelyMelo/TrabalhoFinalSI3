@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\activate.bat" (
    echo Ambiente virtual nao encontrado. Rode o setup.bat primeiro.
    pause
    exit /b 1
)

rem Ativa o ambiente virtual e executa o programa principal.
rem Argumentos extras sao repassados ao main.py, por exemplo:
rem   executar.bat --demo       mostra so a melhor rede ja treinada
rem   executar.bat --sem-tela   treina sem abrir a janela (mais rapido)
call "venv\Scripts\activate.bat"
python main.py %*
pause
