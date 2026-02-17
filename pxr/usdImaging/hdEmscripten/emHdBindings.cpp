#include "pxr/pxr.h"

#include "webSyncDriver.h"

#include <emscripten.h>
#include <emscripten/val.h>
#include <emscripten/bind.h>
using namespace emscripten;

PXR_NAMESPACE_USING_DIRECTIVE

// Embind bindings for HdWebSyncDriver class
// This exposes the driver to JavaScript as: new Module.HdWebSyncDriver(renderInterface, filePath)
// Note: UsdStageRefPtr is already registered in wrapStageJs.cpp
EMSCRIPTEN_BINDINGS(HdBindings) {
    class_<HdWebSyncDriver>("HdWebSyncDriver")
        .constructor<emscripten::val, std::string const&>()
        .function("Draw", &HdWebSyncDriver::Draw)
        .function("SetTime", &HdWebSyncDriver::SetTime)
        .function("GetTime", &HdWebSyncDriver::GetTime)
        .function("GetStage", &HdWebSyncDriver::GetStage)
        .function("getFile", &HdWebSyncDriver::getFile);
}
