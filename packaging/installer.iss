; Build: iscc /DMyAppVersion=0.1.0 packaging\installer.iss   (output: packaging\Output\)
#ifndef MyAppVersion
  #define MyAppVersion "0.0.0-dev"
#endif

[Setup]
AppId={{09E276BF-D9CA-405B-B16A-F083C4EC493A}
AppName=SmolAgent
AppVersion={#MyAppVersion}
AppVerName=SmolAgent {#MyAppVersion}
AppPublisher=walladanger
DefaultDirName={localappdata}\Programs\SmolAgent
DefaultGroupName=SmolAgent
PrivilegesRequired=lowest
OutputDir=Output
OutputBaseFilename=SmolAgent-Setup-{#MyAppVersion}
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\SmolAgent.exe
UninstallDisplayName=SmolAgent
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
DisableProgramGroupPage=yes
; Upgrading over a running SmolAgent: close it first (its engine exits with it), don't restart it afterwards.
CloseApplications=yes
RestartApplications=no
; Show the shortcut box ticked on every install, upgrades included (otherwise an upgrade repeats the old choice).
UsePreviousTasks=no

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"

[InstallDelete]
; An upgrade replaces the bundled libraries wholesale: files left over from an older version (e.g. the v0.2
; Gradio UI) would otherwise sit next to the new ones and can break imports.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\SmolAgent\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\SmolAgent"; Filename: "{app}\SmolAgent.exe"; WorkingDir: "{app}"; Comment: "Ask your car-repair manuals"
Name: "{autodesktop}\SmolAgent"; Filename: "{app}\SmolAgent.exe"; WorkingDir: "{app}"; Comment: "Ask your car-repair manuals"; Tasks: desktopicon

[Run]
; Load every library once during setup (Windows scans each DLL the first time it is loaded), so the first
; launch doesn't pay for it. Never fails the install; touches no user data.
Filename: "{app}\SmolAgent.exe"; Parameters: "--prewarm"; StatusMsg: "Preparing SmolAgent for its first launch..."; Flags: runhidden waituntilterminated
Filename: "{app}\SmolAgent.exe"; Description: "Launch SmolAgent"; Flags: nowait postinstall skipifsilent

; Uninstall removes only the app folder. %LOCALAPPDATA%\SmolAgent (index, engine, models) is left alone.

[Code]
var
  PdfPage: TInputDirWizardPage;

procedure InitializeWizard;
begin
  PdfPage := CreateInputDirPage(wpSelectDir, 'Choose your PDF folder',
    'Where are your car-repair PDFs?',
    'Pick the folder SmolAgent should index. You can leave it blank and choose one later inside the app.',
    False, '');
  PdfPage.Add('');
  PdfPage.Values[0] := '';
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True; { a blank folder is allowed }
end;

function JsonEscape(const S: String): String;
var
  I: Integer;
  C: Integer;
begin
  Result := '';
  for I := 1 to Length(S) do
  begin
    C := Ord(S[I]);
    if S[I] = '\' then Result := Result + '\\'
    else if S[I] = '"' then Result := Result + '\"'
    else if (C < 32) or (C > 126) then Result := Result + '\u' + Lowercase(Format('%.4x', [C]))
    else Result := Result + S[I];
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Cfg, Folder: String;
begin
  if CurStep = ssPostInstall then
  begin
    Folder := Trim(PdfPage.Values[0]);
    Cfg := ExpandConstant('{localappdata}\SmolAgent\config.json');
    if (Folder <> '') and (not FileExists(Cfg)) then
    begin
      ForceDirectories(ExtractFileDir(Cfg));
      SaveStringToFile(Cfg, '{"pdf_folder": "' + JsonEscape(Folder) + '"}', False);
    end;
  end;
end;
