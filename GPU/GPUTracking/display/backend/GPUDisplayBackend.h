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

/// \file GPUDisplayBackend.h
/// \author David Rohr

#ifndef GPUDISPLAYBACKEND_H
#define GPUDISPLAYBACKEND_H

#include "GPUCommonDef.h"
#include "../utils/vecpod.h"
#include <span>
#include <string>
#include <array>
#include <cstddef>
#include <memory>
#include <vector>

union hmm_mat4;

namespace o2::gpu
{
class GPUDisplay;
class GPUDisplayFrontend;
class GPUDisplayMagneticField;
struct GLfb;
class GPUDisplayBackend
{
  friend GPUDisplay;

 public:
  GPUDisplayBackend();
  virtual ~GPUDisplayBackend();

  virtual int32_t ExtInit() { return 0; };

  struct vboList {
    uint32_t first = 0, count = 0; // Range in vertexBufferStart() / vertexBufferCount() of the sector
    int32_t iSector = 0;
  };

  enum drawType {
    POINTS = 0,
    LINES = 1,
    LINE_STRIP = 2
  };

  enum backendTypes {
    TYPE_INVALID = -1,
    TYPE_OPENGL = 0,
    TYPE_VULKAN = 1,
    TYPE_NONE = 2
  };

  struct DrawArraysIndirectCommand {
    DrawArraysIndirectCommand(uint32_t a = 0, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0) : count(a), instanceCount(b), first(c), baseInstance(d) {}
    uint32_t count;
    uint32_t instanceCount;

    uint32_t first;
    uint32_t baseInstance;
  };

  struct FontSymbol {
    int32_t size[2];
    int32_t offset[2];
    int32_t advance;
  };

  virtual uint32_t drawVertices(const vboList& v, const drawType t) = 0;
  virtual uint32_t drawField() { return 0; }
  virtual void ActivateColor(std::array<float, 4>& color) = 0;
  virtual void setQuality() {};
  virtual void SetVSync(bool enable) {};
  enum fpsLimitModes : int32_t { FPS_LIMIT_NONE = 0,
                                 FPS_LIMIT_VSYNC = 1,
                                 FPS_LIMIT_RATE = 2 };   // Values of GPUSettingsDisplayRenderer::fpsLimit
  virtual bool canLimitToVSync() const { return false; } // Rendering is throttled to the refresh rate with VSync (blocking buffer swap / present wait)
  int32_t fpsLimitMode() const;                          // Effective mode: VSync limit without VSync = none, VSync limit not supported by the backend = fpsRate
  virtual bool backendNeedRedraw() { return true; }
  virtual void setDepthBuffer() = 0;
  virtual int32_t InitBackendA() = 0;
  virtual void ExitBackendA() = 0;
  int32_t InitBackend();
  void updateFontScale(float scale); // Rasterize the font again if the display (HiDPI) scale changed
  void ExitBackend();
  virtual void loadDataToGPU(size_t totalVertizes) = 0;
  virtual bool prepareDraw(const hmm_mat4& proj, const hmm_mat4& view, bool requestScreenshot = false, bool toMixBuffer = false, float includeMixImage = 0.f) = 0; // Returns false if the frame must be skipped (no swapchain image available)
  virtual void finishDraw(bool doScreenshot, bool toMixBuffer = false, float includeMixImage = 0.f) = 0;
  virtual void finishFrame(bool doScreenshot, bool toMixBuffer = false, float includeMixImage = 0.f) = 0;
  virtual void prepareText() = 0;
  virtual void finishText() = 0;
  virtual void pointSizeFactor(float factor) = 0;
  virtual void lineWidthFactor(float factor) = 0;
  backendTypes backendType() const { return mBackendType; }
  const char* backendName() const { return mBackendName; }
  virtual void resizeScene(uint32_t width, uint32_t height) {}
  virtual size_t needMultiVBO() { return 0; }
  virtual void GLPrintText(const char* s, float x, float y, float* color, float scale, uint32_t nCharacters) = 0;                                        // nCharacters > 0: at most that many characters, otherwise until the terminating 0
  virtual void GLDrawQuad(const float (&corners)[4][2], const float* color) = 0;                                                                         // Filled quad with the corners counterclockwise, in pixels with y from the bottom, drawn with the text (SOLID_GLYPH)
  void GLDrawLine(float x0, float y0, float x1, float y1, float width, const float* color);                                                              // As GLDrawQuad
  uint32_t GLDrawConsole(float verticalFraction, std::span<const std::string> previous, const std::string& current, int32_t cursorPos, uint32_t scroll); // Console over the top verticalFraction of the window: current text in the lowest line, previous ones above (last one lowest, the last scroll ones skipped), cursor underline at cursorPos (< 0: none); returns the number of previous lines that fit
  static GPUDisplayBackend* getBackend(const char* type);
  std::vector<char> getPixels();
  virtual float getYFactor() const { return 1.0f; }
  virtual int32_t getMaxMSAA() const { return 16; }

 protected:
  virtual void addFontSymbol(int32_t symbol, int32_t sizex, int32_t sizey, int32_t offsetx, int32_t offsety, int32_t advance, void* data) = 0;
  virtual void initializeTextDrawing() = 0;
  virtual void clearFontSymbols() {} // Release glyphs / font atlas before loading the font again
  void loadFont();

  float getDownsampleFactor(bool screenshot = false);
  void fillIndirectCmdBuffer();
  bool smoothFont();

  GPUDisplay* mDisplay = nullptr;
  std::vector<int32_t> mIndirectSectorOffset;
  vecpod<DrawArraysIndirectCommand> mCmdBuffer;
  bool mFreetypeInitialized = false;
  float mFontRasterScale = 1.f;               // Display scale the font was rasterized for
  static constexpr int32_t SOLID_GLYPH = 128; // Fully opaque glyph after the characters (0 - 127), for quads drawn with the text
  float mFontCharWidth = 0.f;                 // Advance of a character of the (monospace) font in logical pixels, 0 without Freetype font
  std::vector<char> mScreenshotPixels;

  static constexpr float SMOOTH_POINT_EXTRA_SIZE = 0.6f;
  static constexpr float SMOOTH_LINE_EXTRA_WIDTH = 0.8f;
  int32_t mDownsampleFactor = 1;

  uint32_t mRenderWidth = 0;
  uint32_t mRenderHeight = 0;
  uint32_t mMaxRenderSize = UINT32_MAX; // Maximum width / height of render targets, set by the backend
  uint32_t mScreenWidth = 0;
  uint32_t mScreenHeight = 0;

  backendTypes mBackendType = TYPE_INVALID;
  const char* mBackendName = nullptr;

  std::unique_ptr<GPUDisplayMagneticField> mMagneticFieldVisualization;
};
} // namespace o2::gpu

#endif
