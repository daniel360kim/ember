; The installer. It asks for no administrator, installs for the user who runs it, and replaces an older version.
;   iscc /DVersion=2.0.0 /DApp=C:\path\to\folder ember.iss

[Setup]
AppId={{7D0C2C57-6E0B-4B5E-9C4E-2B7A4B1F6E52}
AppName=Ember Studio
AppVersion={#Version}
AppVerName=Ember Studio {#Version}
AppPublisher=Ember
AppPublisherURL=https://github.com/daniel360kim/ember
DefaultDirName={autopf}\Ember Studio
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
; Held by studio/desktop.py while the program runs. Its files cannot be replaced then, so the user is asked to close it.
AppMutex=EmberStudioIsRunning
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
SetupIconFile=ember.ico
UninstallDisplayIcon={app}\ember.ico
UninstallDisplayName=Ember Studio
WizardStyle=modern
Compression=lzma2/normal
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
OutputBaseFilename=Ember-Studio-{#Version}-Windows-Setup

[Tasks]
Name: desktopicon; Description: "Put an icon on the desktop"

[InstallDelete]
; Files of an older version that the new one no longer has would be imported all the same.
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\examples"

[Files]
Source: "{#App}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Ember Studio"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m ember_sim.studio.desktop"; WorkingDir: "{app}"; IconFilename: "{app}\ember.ico"; Comment: "Design, simulate and steer rockets"
Name: "{autodesktop}\Ember Studio"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m ember_sim.studio.desktop"; WorkingDir: "{app}"; IconFilename: "{app}\ember.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-m ember_sim.studio.desktop"; WorkingDir: "{app}"; Description: "Start Ember Studio"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Python leaves compiled modules behind. The user's designs and runs are not here and stay.
Type: filesandordirs; Name: "{app}"
