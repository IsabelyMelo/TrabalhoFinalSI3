@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  Configurando o ambiente do Trabalho Final
echo ============================================

rem 1. Criar o ambiente virtual (se ainda nao existir)
if exist "venv\Scripts\python.exe" (
    echo [1/4] Ambiente virtual ja existe.
) else (
    echo [1/4] Criando ambiente virtual...
    python -m venv venv
    if errorlevel 1 (
        echo ERRO: nao foi possivel criar o venv. Verifique se o Python esta instalado e no PATH.
        pause
        exit /b 1
    )
)

rem 2. Liberar a execucao de scripts no PowerShell (RemoteSigned) como administrador, se necessario
echo [2/4] Verificando a politica de execucao do PowerShell...
set "POLITICA="
for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "Get-ExecutionPolicy"`) do set "POLITICA=%%p"
echo       Politica atual: %POLITICA%
if /i "%POLITICA%"=="RemoteSigned" goto politica_ok
if /i "%POLITICA%"=="Unrestricted" goto politica_ok
if /i "%POLITICA%"=="Bypass" goto politica_ok
echo       Definindo RemoteSigned (confirme a janela de administrador)...
powershell -NoProfile -Command "Start-Process powershell -Verb RunAs -Wait -ArgumentList '-NoProfile -Command Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Force'"
for /f "usebackq delims=" %%p in (`powershell -NoProfile -Command "Get-ExecutionPolicy"`) do set "POLITICA=%%p"
echo       Politica agora: %POLITICA%
:politica_ok

rem 3. Ativar o ambiente virtual
echo [3/4] Ativando o ambiente virtual...
call "venv\Scripts\activate.bat"

rem 4. Instalar as dependencias
echo [4/4] Instalando dependencias...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERRO: falha ao instalar as dependencias.
    pause
    exit /b 1
)

echo.
echo Pronto! Use executar.bat para rodar o projeto.
pause
