// Abstract TVC controller interface: estimated state in, gimbal command out.
// PidController implements it today; the learned MLP policy will implement
// the same interface later, so the flight loop never cares which is active.
//
// Pure C++17 — no Arduino.h.

#pragma once

#include "ctrl_types.h"

namespace ctrl {

class Controller {
public:
  virtual ~Controller() = default;
  virtual GimbalCmd Update(const CtrlInput& in, float dt) = 0;
  virtual void Reset() = 0;
};

}  // namespace ctrl
