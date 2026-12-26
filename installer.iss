; --- Определение основных констант приложения ---
; Нативное GUI-приложение (Rust + egui/eframe). Сборка инсталлятора:
;   1) cargo build --release
;   2) ISCC.exe installer.iss
#define MyAppName "TSPICE Laboratory"
#define MyAppVersion "0.1.0"
#define MyAppPublisher "TSPICE Laboratory Team"
#define MyAppURL "https://github.com"
#define MyAppExeName "tspice_laboratory.exe"

[Setup]
; Уникальный идентификатор приложения (сгенерируйте новый в IDE Inno Setup: Tools -> Generate GUID)
AppId={{A1B2C3D4-E5F6-7A8B-9C0D-E1F2A3B4C5D6}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
LicenseFile=LICENSE
DefaultDirName={autopf}\{#MyAppName}
DisableDirPage=no
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
; Можно установить и без прав администратора: тогда autopf разрешается
; в каталог Programs внутри профиля пользователя.
PrivilegesRequiredOverridesAllowed=dialog
; Каталог данных пользователя используется осознанно: типичный сценарий -
; установка самим пользователем. Приложение также само создаёт свои данные
; в локальном каталоге профиля, если каталог установки недоступен на запись.
UsedUserAreasWarning=no
; Папка для сохранения готового инсталлятора
OutputDir=.\dist_installer
OutputBaseFilename=TSPICE_Laboratory_Setup_{#MyAppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; Нативное ядро и wgpu/glow — строго 64-битные
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Главный исполняемый файл (cargo build --release). Все ресурсы (геометрии,
; шрифты, WGSL-шейдеры, seed-скрипты БД) встроены в бинарник через include_str!/include_bytes!,
; поэтому дополнительных DLL и файлов не требуется.
Source: ".\target\release\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
; Примеры измерений (IDVG/IDVD/CV) — только для чтения, как стартовые данные
Source: ".\data\examples\*"; DestDir: "{app}\examples"; Flags: ignoreversion recursesubdirs createallsubdirs
; Текст лицензии MIT
Source: ".\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Dirs]
; Рабочая папка приложения: здесь создаются БД (data\tspice_lab.sqlite)
; и артефакты задач (data\artifacts). Каталог должен быть доступен на запись
; обычному пользователю, поэтому Program Files не используется.
Name: "{localappdata}\{#MyAppName}\data"

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{localappdata}\{#MyAppName}"
Name: "{group}\{#MyAppName} (примеры измерений)"; Filename: "{app}\examples"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{localappdata}\{#MyAppName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{localappdata}\{#MyAppName}"; Description: "{cm:LaunchProgram,TSPICE Laboratory}"; Flags: nowait postinstall skipifsilent
