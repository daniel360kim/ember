Ember Studio designs rockets, simulates their flights and teaches them to steer. This package is for Windows 10 and 11 (64 bit).
It brings everything along: nothing else has to be installed, and there is no command line.

**New in 2.0.0-beta.2**

- A damaged or huge CAD file can no longer take the program down. It says why it cannot read the file.
- Flights are much faster once Ember has compiled its physics: a single one takes a moment, a batch of 200 a few seconds.
- What a calibration has found can go into the rocket itself, and altimeter logs of many makers are read without help.
- Numbers mean the same on every page. The least stability counts from the moment the rocket leaves the rod, a batch shows its median with the range that holds 90 percent of the flights, and "success" says what is meant.
- One of the first requests after the start could fail. It waits now until everything is loaded.

Do not rely on "Lands safely" yet: it still counts rockets that hit the ground hard because their parachute opened too late. The next version will tell them apart.

**Install**

1. Download **Ember-Studio-…-Windows-Setup.exe** below (400 MB) and open it. Installed it takes 2 GB. An older version is replaced, and your rockets stay.
2. Windows says that it does not know the program, because it is not signed. Click **More info**, then **Run anyway**.
3. Click through the installer. It needs no administrator.
4. Start **Ember Studio** from the Start menu or the desktop.

Your rockets and flights are in the folder `Ember` in your user folder. They stay when the program is updated or removed. To update,
download the new installer and open it.

**Good to know**

- This is a beta. The rocket *Atlas* that comes with it is an example with made-up dimensions.
- In the first minutes, previews and flights are slow: Ember compiles its physics for your processor. After that a flight takes some seconds.
- Parts from CAD are imported on the **Design** page: **Import**, then choose a STEP or STL file.
- If something goes wrong, the file `%LOCALAPPDATA%\Ember Studio\log.txt` says what happened.
