// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file GPUDisplayFrontend.h
/// \author David Rohr

#ifndef GPUDISPLAYFRONTEND_H
#define GPUDISPLAYFRONTEND_H

#include "GPUCommonDef.h"
#include "GPUDisplayInterface.h"
#include "GPUDisplayFrontendKeyVars.h"
#include <atomic>
#include <memory>
#include <chrono>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace o2::gpu
{
struct GPUDisplayGUIUpdate;
class GPUReconstruction;
class GPUDisplay;
class GPUDisplayBackend;
class GPUDisplayGUIWrapper;
class GPUDisplayConsole;
struct GPUDisplayGUIChannel;

class GPUDisplayFrontend : public GPUDisplayFrontendInterface, public GPUDisplayFrontendKeyVars
{
  friend class GPUDisplay;

 public:
  GPUDisplayFrontend();
  ~GPUDisplayFrontend() override;

  enum frontendTypes {
    TYPE_INVALID = -1,
    TYPE_WIN32 = 0,
    TYPE_X11 = 1,
    TYPE_GLUT = 2,
    TYPE_GLFW = 3,
    TYPE_WAYLAND = 4,
    TYPE_NONE = 5
  };

  // Compile time minimum version checked in display/CMakeLists.txt (OpenGL 4.6 headers for SPIR-V shaders), keep in sync!
  static constexpr int32_t GL_MIN_VERSION_MAJOR = 4;
  static constexpr int32_t GL_MIN_VERSION_MINOR = 6;

  int32_t StartDisplay();                      // Start the display: spawns the frontend thread (FrontendThreadWrapper, calls InitDisplay), returns after both threads are initialized
  void StopDisplay() override;                 // Stop the display. Display thread should call ExitDisplay. Functions waits for display thread to terminate
  virtual void SwitchFullscreen(bool set) = 0; // Toggle full-screen mode
  virtual void ToggleMaximized(bool set) = 0;  // Maximize window
  virtual void SetVSync(bool enable) = 0;      // Enable / disable vsync
  virtual bool canSetVSync() { return false; } // OpenGL: swap interval can be set
  GPUDisplayBackend* backend();
  static GPUDisplayFrontend* getFrontend(const char* type);
  virtual void getSize(int32_t& width, int32_t& height) { width = height = 0; }
  virtual float getRefreshRate() { return 0.f; }        // Refresh rate of the display the window is on in Hz, 0 = unknown
  virtual float getDisplayScale() const { return 1.f; } // HiDPI scale factor: physical pixels per logical pixel, text positions and sizes are scaled by it
  virtual int32_t getVulkanSurface(void* instance, void* surface) { return 1; }
  virtual uint32_t getReqVulkanExtensions(const char**& p) { return 0; };

  int32_t getDisplayControl() const override;
  void setDisplayControl(int32_t v) override;
  void sendExternalGUIKey(int32_t v, uint32_t translationMode = 0, uint64_t extendedKey = 0) override;

  frontendTypes frontendType() const { return mFrontendType; }
  const char* frontendName() const override { return mFrontendName; }

  int32_t startGUI();
  void stopGUI();
  bool isGUIRunning();

 protected:
  virtual int32_t FrontendMain() = 0;
  virtual void StopDisplayA();
  void FrontendThreadWrapper(); // Runs FrontendMain in mFrontendThread
  void waitForFPSLimit();       // Sleep until the next frame is due according to fpsRate (only in FPS_LIMIT_RATE mode, see GPUDisplayBackend::fpsLimitMode), or until an external config update is signalled
  void signalConfigUpdate();    // Signal a config update from an external source (console keys, Qt GUI), wakes up waitForFPSLimit

  static constexpr int32_t INIT_WIDTH = 1024, INIT_HEIGHT = 768;                        // Initial window size, before maximizing
  static constexpr int32_t MIN_WIDTH = 200, MIN_HEIGHT = 150;                           // Minimum window size
  static constexpr const char* DISPLAY_WINDOW_NAME = "GPU CA Standalone Event Display"; // Title of event display set by backend
  static constexpr uint32_t N_SPECIAL_KEYS = 32;
  static constexpr uint32_t SPECIAL_KEYS_SHIFTED = 255;
  static constexpr uint32_t N_TOTAL_KEYS = 256 + N_SPECIAL_KEYS;

  std::mutex mExternalGUIKeyMutex;
  std::vector<int32_t> mExternalGUIKeys; // Keys sent by external entity (usually console), may be ignored by backend.
  std::mutex mConfigUpdateMutex;
  std::condition_variable mConfigUpdateCV; // Notified by signalConfigUpdate
  bool mConfigUpdatePending = false;       // Protected by mConfigUpdateMutex, set by signalConfigUpdate, cleared by HandleExternalGUISignals
  std::mutex mExitStateMutex;
  std::condition_variable mDisplayStoppedCV; // Notified with mExitStateMutex held when the frontend sets mDisplayRunning to false, StopDisplay waits for it
  std::condition_variable mInitCV;           // With mExitStateMutex: InitDisplay (frontend thread) and StartDisplay (main thread) wait for each other at their end
  std::thread mFrontendThread;               // Started by StartDisplay, joined by StopDisplay
  bool mStartDisplayDone = false;            // Protected by mExitStateMutex
  bool mStartupScriptDone = false;           // GPUSettingsDisplay::runScript runs after the first (suspended) frame
  std::array<uint8_t, KEY_MAP_MAX> mKeyDownMap = {};

  // Keyboard / Mouse actions
  bool mMouseDn = false;             // Mouse button down
  bool mMouseDnR = false;            // Right mouse button down
  bool mMouseDnM = false;            // Middle mouse button down, as left + right
  float mMouseDnX, mMouseDnY;        // X/Y position where mouse button was pressed
  float mMouseMvX, mMouseMvY;        // Current mouse pointer position
  int32_t mMouseWheel = 0;           // Incremental value of mouse wheel, ca +/- 100 per wheel tick
  bool mKeys[256] = {false};         // Array of mKeys currently pressed (not while the console is shown)
  std::vector<uint8_t> mKeyCodeDown; // Entry of mKeys each physical key set when pressed, the release translates differently if SHIFT changed in between

  void keyPressed(int32_t keyCode, int32_t key) // keyCode: physical key (frontend specific, key itself if the frontend has none, negative: unknown), key: index in mKeys
  {
    mKeys[key] = key == KEY_SHIFT || !consoleShown();
    if (keyCode >= 0) {
      if ((size_t)keyCode >= mKeyCodeDown.size()) {
        mKeyCodeDown.resize(keyCode + 1);
      }
      mKeyCodeDown[keyCode] = key;
    }
  }
  void keyReleased(int32_t keyCode, int32_t key)
  {
    mKeys[key] = false;
    if (keyCode >= 0 && (size_t)keyCode < mKeyCodeDown.size()) {
      mKeys[mKeyCodeDown[keyCode]] = false;
      mKeyCodeDown[keyCode] = 0;
    }
  }
  int32_t mDisplayHeight = INIT_HEIGHT;
  int32_t mDisplayWidth = INIT_WIDTH;

  std::chrono::steady_clock::time_point mNextFrameTime;

  GPUDisplay* mDisplay = nullptr;        // Ptr to display, not owning, set by display when it connects to backend
  GPUDisplayBackend* mBackend = nullptr; // Ptr to backend, not owning

  frontendTypes mFrontendType = TYPE_INVALID;
  const char* mFrontendName = nullptr;
  std::atomic<bool> mDisplayRunning = false; // Set at the end of a successful InitDisplay, StopDisplay waits for it to become false again

  std::unique_ptr<GPUDisplayGUIChannel> mGUIChannel; // Must outlive mGUI
  std::unique_ptr<GPUDisplayGUIWrapper> mGUI;

  int32_t HandleUpdatesAndDrawGLScene(bool suspended = false); // Handle external GUI signals and config changes, then draw the scene (suspended: only update, no drawing, e.g. for a hidden window)

  void HandleKey(uint8_t key);                     // Callback for handling key presses
  bool consoleShown() const;                       // Key presses go to the console, frontends do not set mKeys
  bool keyMapDown(uint32_t id) const;              // Key of the KEY_MAP_* mapping held, never for unbound ones
  void HandleExternalGUISignals();                 // Callback to handle signals from external GUIs
  bool processKeyLambda(uint32_t key);             // Process key lambda callback
  uint32_t shiftedKey(uint32_t key) const;         // Special keys with SHIFT held at code + SPECIAL_KEYS_SHIFTED, as in configKeys
  void showConfigInfo(uint32_t index);             // Info for a changed option (index in the config RTTI): its info callback, or "struct.option changed to value"
  void ResizeScene(int32_t width, int32_t height); // Callback when GL window is resized
  int32_t InitDisplay(bool initFailure = false);   // Callback to initialize the GL Display (to be called in StartDisplay)
  void ExitDisplay();                              // Callback to clean up the GL Display
  int32_t& drawTextFontSize();
  bool vsyncEnabled() const;                            // VSync setting (drawQualityVSync)
  void setWindowState(bool fullScreen, bool maximized); // Sync the settings if the window manager changed the window state
  void focusLost();                                     // Release all keys and mouse buttons when the window loses focus, since the release events go to another window
  void applyInitialWindowState();                       // Switch to fullscreen / maximize at startup according to the settings
  void requestFullScreen(bool set);                     // Call SwitchFullscreen / ToggleMaximized only if the state differs from the last requested or reported (setWindowState) one
  void requestMaximized(bool set);

 private:
  struct GPUDisplayFrontendConfig;
  struct configRTTIExt;
  std::unique_ptr<GPUDisplayFrontendConfig, void (*)(GPUDisplayFrontendConfig*)> mConfiguration{nullptr, nullptr}; // Deleter set in GPUDisplayFrontendConfig.cxx, the only place where GPUDisplayFrontendConfig is defined

  void HandleExternalGUIKeys();
  static int32_t translateExternalKey(uint32_t translationMode, uint64_t extendedKey); // Key code of an encoded key of sendExternalGUIKey (+ SPECIAL_KEYS_SHIFTED with SHIFT), -1 if unknown
  void buildConsoleCommands();                                                         // Fills mConsole->mConsoleCommands, GPUDisplayFrontendConfigConsole.inc (commands need the config RTTI)
  std::unique_ptr<GPUDisplayConsole> mConsole;
  bool mWindowFullScreen = false, mWindowMaximized = false; // Window state last requested or reported by the window system
  template <typename... Args>
  void add_key_binding(Args&&... args); // KEY_LAMBDA(key, ...) entries, the help text, and optionally the keys to show in the help text, only used in GPUDisplayFrontendConfig.cxx
  template <typename... Args>
  void add_gui_binding(Args&&... args);                   // GUI_LAMBDA(name, ...) entries shown in one frame of the Qt GUI, and optionally its description and a flag to place the elements horizontally (default vertically), only used in GPUDisplayFrontendConfig.cxx
  void setGUILayout(GPUDisplayGUIChannel& channel) const; // Copy the GUI elements of the add_gui_binding calls to the channel
  void applyGUIValues(const GPUDisplayGUIUpdate& update); // Call the setter of the GUI elements changed in the GUI (element id, value), and show the info of their options
  void listConfig();
  const std::vector<std::string>& getHelpText();                       // Help text of all key bindings, one line per binding, rebuilt after key bindings changed
  void listKeys(const std::function<void(const std::string&)>& print); // Bound keys with action / key down mapping and option, then unbound actions and mappings, then the key down mappings with their keys, one line per call
};
} // namespace o2::gpu

#endif
