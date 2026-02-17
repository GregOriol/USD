//
// Copyright 2016 Pixar
//
// Licensed under the Apache License, Version 2.0 (the "Apache License")
// with the following modification; you may not use this file except in
// compliance with the Apache License and the following modification to it:
// Section 6. Trademarks. is deleted and replaced with:
//
// 6. Trademarks. This License does not grant permission to use the trade
//    names, trademarks, service marks, or product names of the Licensor
//    and its affiliates, except as required to comply with Section 4(c) of
//    the License and to reproduce the content of the NOTICE file.
//
// You may obtain a copy of the Apache License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the Apache License with the above modification is
// distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied. See the Apache License for the specific
// language governing permissions and limitations under the Apache License.
//
#include "webRenderDelegate.h"
#include "pxr/base/gf/vec2f.h"
#include "pxr/imaging/hd/bufferArray.h"
#include "pxr/imaging/hd/material.h"
#include "pxr/imaging/hd/mesh.h"
#include "pxr/imaging/hd/points.h"
#include "pxr/imaging/hd/extComputation.h"
#include "pxr/imaging/hd/bprim.h"
#include "pxr/imaging/hd/tokens.h"
#include "pxr/imaging/hd/repr.h"
#include "pxr/imaging/hd/resourceRegistry.h"
#include "pxr/imaging/hdSt/strategyBase.h"
#include "pxr/imaging/hd/unitTestNullRenderPass.h"
#include "pxr/imaging/hd/meshUtil.h"
#include "pxr/imaging/hd/smoothNormals.h"
#include "pxr/imaging/hd/vtBufferSource.h"
#include "pxr/imaging/hd/sceneDelegate.h"

// SdfAssetPath for explicit material parameter conversion (avoids embind ODR issue)
#include "pxr/usd/sdf/assetPath.h"
// Embind type conversion specializations - must be visible in any TU
// that converts these types via VtValue::_GetJsVal() / emscripten::val()
#include "pxr/base/tf/wrapTokenJs.h"
#include "pxr/usd/sdf/wrapAssetPathJs.h"
#include "pxr/usd/sdf/wrapPathJs.h"

#include <iostream>

using namespace emscripten;

PXR_NAMESPACE_OPEN_SCOPE

const std::map<HdInterpolation, std::string> InterpolationStrings = {
    {HdInterpolationConstant, "constant"},
    {HdInterpolationUniform, "uniform"},
    {HdInterpolationVarying, "varying"},
    {HdInterpolationVertex, "vertex"},
    {HdInterpolationFaceVarying, "facevarying"},
    {HdInterpolationInstance, "instance"}
};

void _runInMainThread(int funPointer) {
    std::function<void()>  *function = reinterpret_cast<std::function<void()>*>(funPointer);
    (*function)();
}

// Only the main thread can communicate with the JS interpreter (other threads run in web workers).
// All direct invocations of JS functions need to go through the main thread.
void runInMainThread(std::function<void()> fun) {
    emscripten_sync_run_in_main_runtime_thread(EM_FUNC_SIG_VI, _runInMainThread, (void *) &fun);
}

// Null RPrim that does nothing - used for skeleton debug visualization meshes
class NullRprim final : public HdMesh {
public:
    NullRprim(SdfPath const& id) : HdMesh(id) {}
    virtual ~NullRprim() = default;

    void Sync(HdSceneDelegate *delegate, HdRenderParam *renderParam,
              HdDirtyBits *dirtyBits, TfToken const &reprToken) override {
        // Do nothing - this is an invisible mesh
        *dirtyBits &= ~HdChangeTracker::AllSceneDirtyBits;
    }

    HdDirtyBits GetInitialDirtyBitsMask() const override {
        return HdChangeTracker::Clean;
    }

    void Finalize(HdRenderParam *renderParam) override {}

protected:
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override {
        return bits;
    }

    void _InitRepr(TfToken const &reprToken, HdDirtyBits *dirtyBits) override {}
};

class Emscripten_Rprim final : public HdMesh {
public:
    Emscripten_Rprim(TfToken const& typeId,
                 SdfPath const& id,
                 emscripten::val renderDelegateInterface)
     : HdMesh(id)
     , _typeId(typeId)
     , _renderDelegateInterface(renderDelegateInterface)
     , _rPrim(val::undefined())
     , _meshUtil(NULL)
     , _adjacencyValid(false)
     , _normalsValid(false)
    {
      _rPrim = _renderDelegateInterface.call<val>("createRPrim", std::string(typeId.GetText()), id.GetAsString());
    }

    virtual ~Emscripten_Rprim() = default;

    virtual void Sync(HdSceneDelegate *delegate,
                      HdRenderParam   *renderParam,
                      HdDirtyBits     *dirtyBits,
                      TfToken const   &reprToken) override
    {
        // Get the id of this mesh. This is used to get various resources associated with it.
        SdfPath const& id = GetId();

        // Materials need to be synced before primvars, to allow the JS side to apply primvar information like
        // displayColor if no other material is set.
        if (*dirtyBits & HdChangeTracker::DirtyMaterialId) {
            auto materialId = delegate->GetMaterialId(id);
            runInMainThread([&]() {
                _rPrim.call<void>("setMaterial", materialId.GetAsString());
            });
        }

        // Update points
        if (HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, HdTokens->points)) {
            bool pointsUpdated = false;

            // Check for ExtComputation-based skinning (must be checked BEFORE
            // delegate->Get() which returns unskinned rest points for skinned meshes)
            if (!_hasSkinning) {
                // First time: discover if this mesh has skinning computations
                HdExtComputationPrimvarDescriptorVector compPrimvars =
                    delegate->GetExtComputationPrimvarDescriptors(id, HdInterpolationVertex);
                for (const auto& cpv : compPrimvars) {
                    if (cpv.name == HdTokens->points) {
                        _skinningCompId = cpv.sourceComputationId;
                        _hasSkinning = true;
                        break;
                    }
                }
            }

            if (_hasSkinning) {
                // Cache constant skinning data on first frame
                if (!_skinningDataCached) {
                    HdExtComputationInputDescriptorVector inputs =
                        delegate->GetExtComputationInputDescriptors(_skinningCompId);

                    VtVec3fArray restPoints;
                    GfMatrix4f geomBindXform;
                    bool hasConstantInfluences = false;

                    for (const auto& inp : inputs) {
                        VtValue val = delegate->GetExtComputationInput(inp.sourceComputationId, inp.name);
                        if (inp.name == TfToken("restPoints") && val.IsHolding<VtVec3fArray>()) {
                            restPoints = val.UncheckedGet<VtVec3fArray>();
                        } else if (inp.name == TfToken("geomBindXform")) {
                            if (val.IsHolding<GfMatrix4f>()) {
                                geomBindXform = val.UncheckedGet<GfMatrix4f>();
                            } else if (val.IsHolding<GfMatrix4d>()) {
                                geomBindXform = GfMatrix4f(val.UncheckedGet<GfMatrix4d>());
                            }
                        } else if (inp.name == TfToken("influences") && val.IsHolding<VtVec2fArray>()) {
                            _influences = val.UncheckedGet<VtVec2fArray>();
                        } else if (inp.name == TfToken("numInfluencesPerComponent") && val.IsHolding<int>()) {
                            _numInfluencesPerComponent = val.UncheckedGet<int>();
                        } else if (inp.name == TfToken("hasConstantInfluences") && val.IsHolding<bool>()) {
                            hasConstantInfluences = val.UncheckedGet<bool>();
                        }
                    }

                    // Pre-transform rest points by geomBindXform (constant)
                    _boundRestPoints.resize(restPoints.size());
                    for (size_t i = 0; i < restPoints.size(); ++i) {
                        _boundRestPoints[i] = geomBindXform.Transform(restPoints[i]);
                    }

                    _useConstantInfluences = hasConstantInfluences ||
                        (_influences.size() == (size_t)_numInfluencesPerComponent);
                    _skinningDataCached = true;
                }

                // Only fetch time-varying skinning transforms each frame
                VtMatrix4fArray skinningXforms;
                VtValue val = delegate->GetExtComputationInput(_skinningCompId, TfToken("skinningXforms"));
                if (val.IsHolding<VtMatrix4fArray>()) {
                    skinningXforms = val.UncheckedGet<VtMatrix4fArray>();
                }

                // Perform CPU skinning
                if (_boundRestPoints.size() > 0 && skinningXforms.size() > 0 &&
                    _numInfluencesPerComponent > 0 && _influences.size() > 0) {
                    _points.resize(_boundRestPoints.size());

                    const int numInf = _numInfluencesPerComponent;
                    const bool constInf = _useConstantInfluences;
                    const GfVec2f* infData = _influences.cdata();
                    const size_t infSize = _influences.size();
                    const GfMatrix4f* xforms = skinningXforms.cdata();
                    const int numXforms = (int)skinningXforms.size();
                    const GfVec3f* restData = _boundRestPoints.cdata();

                    for (size_t i = 0; i < _boundRestPoints.size(); ++i) {
                        const GfVec3f& initialP = restData[i];
                        GfVec3f skinnedPoint(0, 0, 0);
                        size_t influenceStart = constInf ? 0 : (i * numInf);

                        for (int j = 0; j < numInf; ++j) {
                            size_t influenceIdx = influenceStart + j;
                            if (influenceIdx >= infSize) break;

                            int jointIdx = static_cast<int>(infData[influenceIdx][0]);
                            float weight = infData[influenceIdx][1];

                            if (weight != 0.0f && jointIdx >= 0 && jointIdx < numXforms) {
                                skinnedPoint += weight * xforms[jointIdx].TransformAffine(initialP);
                            }
                        }
                        _points[i] = skinnedPoint;
                    }
                    _normalsValid = false;
                    pointsUpdated = true;
                } else if (_boundRestPoints.size() > 0) {
                    _points = _boundRestPoints;
                    _normalsValid = false;
                    pointsUpdated = true;
                }
            }

            if (!pointsUpdated) {
                // Non-skinned mesh: get points directly
                VtValue value = delegate->Get(id, HdTokens->points);
                if (!value.IsEmpty() && value.IsHolding<VtVec3fArray>()) {
                    _points = value.Get<VtVec3fArray>();
                    _normalsValid = false;
                    pointsUpdated = true;
                }
            }

            if (pointsUpdated && _points.size() > 0) {
                runInMainThread([&]() {
                    _rPrim.call<void>("updatePoints", val(typed_memory_view(3 * _points.size(), reinterpret_cast<float*>(_points.data()))));
                });
            }
        }

        if (HdChangeTracker::IsTopologyDirty(*dirtyBits, id)) {
            // When pulling a new topology, we don't want to overwrite the
            // refine level or subdiv tags, which are provided separately by the
            // scene delegate, so we save and restore them.
            // TODO: This was copied from the Embree mesh class. We don't actually pull subdiv and refine information, since we're not handling that kind of geometry. We always only create a triangulated mesh.
            PxOsdSubdivTags subdivTags = _topology.GetSubdivTags();
            int refineLevel = _topology.GetRefineLevel();
            _topology = HdMeshTopology(delegate->GetMeshTopology(id), refineLevel);
            _topology.SetSubdivTags(subdivTags);

            // Triangulate the input faces.
            if (_meshUtil != NULL) delete _meshUtil;
            _meshUtil = new HdMeshUtil(&_topology, GetId());
            _meshUtil->ComputeTriangleIndices(&_triangulatedIndices, &_trianglePrimitiveParams);

            runInMainThread([&]() {
                _rPrim.call<void>("updateIndices", val(typed_memory_view(3 * _triangulatedIndices.size(), reinterpret_cast<int32_t*>(_triangulatedIndices.data()))));
            });

            _normalsValid = false;
            _adjacencyValid = false;
        }

        // Sync primvars
        if (HdChangeTracker::IsAnyPrimvarDirty(*dirtyBits, id)) {
            _SyncPrimvars(delegate, *dirtyBits);
        }

        // TODO: Various sources, such as surface representation description, the topology scheme, or the availablity
        // of authored normals (as a primvar) can impact whether we want to calculate smooth normals or not. We ignore
        // all this and simply always generate them.
        _smoothNormals = true;

        // Update the smooth normals in steps:
        // 1. If the topology is dirty, update the adjacency table, a processed
        //    form of the topology that helps calculate smooth normals quickly.
        // 2. If the points are dirty, update the smooth normal buffer itself.
        if (_smoothNormals && !_adjacencyValid) {
            _adjacency.BuildAdjacencyTable(&_topology);
            _adjacencyValid = true;
            // If we rebuilt the adjacency table, force a rebuild of normals.
            _normalsValid = false;
        }

        if (_smoothNormals && !_normalsValid) {
            _computedNormals = Hd_SmoothNormals::ComputeSmoothNormals(
                &_adjacency, _points.size(), _points.cdata());
            _normalsValid = true;

            runInMainThread([&]() {
                _rPrim.call<void>("updateNormals", val(typed_memory_view(3 * _computedNormals.size(), reinterpret_cast<float*>(_computedNormals.data()))));
            });
        }

        if (HdChangeTracker::IsTransformDirty(*dirtyBits, id)) {
            _transform = GfMatrix4f(delegate->GetTransform(id));
            runInMainThread([&]() {
                _rPrim.call<void>("setTransform", val(typed_memory_view(16, reinterpret_cast<float*>(_transform.data()))));
            });
        }

        *dirtyBits &= ~HdChangeTracker::AllSceneDirtyBits;
    }


    virtual HdDirtyBits GetInitialDirtyBitsMask() const override
    {
        // Set all bits except the varying flag
        return  (HdChangeTracker::AllSceneDirtyBits) &
                (~HdChangeTracker::Varying);
    }

    virtual HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override
    {
        return bits;
    }


protected:
    virtual void _InitRepr(TfToken const &reprToken,
                           HdDirtyBits *dirtyBits) override
    {
        _ReprVector::iterator it = std::find_if(_reprs.begin(), _reprs.end(),
                                                _ReprComparator(reprToken));
        if (it == _reprs.end()) {
            _reprs.emplace_back(reprToken, HdReprSharedPtr());
        }
    }

private:
    TfToken _typeId;
    emscripten::val _renderDelegateInterface;
    emscripten::val _rPrim;
    HdMeshUtil *_meshUtil;

    VtVec3iArray _triangulatedIndices;
    VtIntArray _trianglePrimitiveParams;
    VtVec3fArray _computedNormals;

    HdMeshTopology _topology;
    GfMatrix4f _transform;
    VtVec3fArray _points;
    Hd_VertexAdjacency _adjacency;

    bool _adjacencyValid;
    bool _normalsValid;
    bool _smoothNormals;

    // Skeletal animation support
    bool _hasSkinning = false;
    SdfPath _skinningCompId;
    // Cached constant skinning data (set once, reused every frame)
    bool _skinningDataCached = false;
    VtVec3fArray _boundRestPoints;  // rest points pre-transformed by geomBindXform
    VtVec2fArray _influences;
    int _numInfluencesPerComponent = 0;
    bool _useConstantInfluences = false;

    // Send primvar data to JS
    void _SendPrimvar(const VtValue &value, const std::string &name, const HdInterpolation &interpolation)
    {
        const std::string &ip = InterpolationStrings.at(interpolation);
        if (value.CanCast<VtVec2fArray>()) {
            VtVec2fArray primvarData = value.Get<VtVec2fArray>();
            _rPrim.call<void>("updatePrimvar", name, val(typed_memory_view(2 * primvarData.size(), reinterpret_cast<float*>(primvarData.data()))), 2, ip);
        }
        if (value.CanCast<VtVec3fArray>()) {
            VtVec3fArray primvarData = value.Get<VtVec3fArray>();
            _rPrim.call<void>("updatePrimvar", name, val(typed_memory_view(3 * primvarData.size(), reinterpret_cast<float*>(primvarData.data()))), 3, ip);
        }
        if (value.CanCast<VtVec4fArray>()) {
            VtVec4fArray primvarData = value.Get<VtVec4fArray>();
            _rPrim.call<void>("updatePrimvar", name, val(typed_memory_view(4 * primvarData.size(), reinterpret_cast<float*>(primvarData.data()))), 4, ip);
        }
    }

    void _SyncPrimvars(HdSceneDelegate *delegate,
                       HdDirtyBits      dirtyBits)
    {
        runInMainThread([&]() {
            SdfPath const &id = GetId();
            for (size_t interpolation = HdInterpolationConstant;
                        interpolation < HdInterpolationCount;
                        ++interpolation) {
                HdInterpolation ip = static_cast<HdInterpolation>(interpolation);
                HdPrimvarDescriptorVector primvars = GetPrimvarDescriptors(delegate, ip);

                size_t numPrimVars = primvars.size();
                for (size_t primVarNum = 0;
                            primVarNum < numPrimVars;
                        ++primVarNum) {
                    HdPrimvarDescriptor const &primvar = primvars[primVarNum];

                    if (HdChangeTracker::IsPrimvarDirty(dirtyBits,
                                                        id,
                                                        primvar.name)) {
                        VtValue value = GetPrimvar(delegate, primvar.name);

                        switch(ip) {
                            case HdInterpolationFaceVarying: {
                                HdVtBufferSource buffer(primvar.name, value);

                                VtValue triangulated;
                                if (!_meshUtil->ComputeTriangulatedFaceVaryingPrimvar(
                                        buffer.GetData(),
                                        buffer.GetNumElements(),
                                        buffer.GetTupleType().type,
                                        &triangulated)) {
                                    TF_CODING_ERROR("[%s] Could not triangulate face-varying data.",
                                        primvar.name.GetText());
                                    continue;
                                }

                                _SendPrimvar(triangulated, primvar.name.GetString(), ip);
                                break;
                            }
                            case HdInterpolationConstant:
                            case HdInterpolationUniform:
                            case HdInterpolationVertex: {
                                _SendPrimvar(value, primvar.name.GetString(), ip);
                                break;
                            }
                            default:
                                TF_WARN("Unsupported interpolation type '%s' for primvar %s",
                                    InterpolationStrings.at(ip).c_str(),
                                    primvar.name.GetText());
                        }
                    }
                }
            }
        });
    }

    Emscripten_Rprim()                                 = delete;
    Emscripten_Rprim(const Emscripten_Rprim &)             = delete;
    Emscripten_Rprim &operator =(const Emscripten_Rprim &) = delete;
};

class Emscripten_Material final : public HdMaterial {
public:
    Emscripten_Material(SdfPath const& id, emscripten::val renderDelegateInterface) :
      HdMaterial(id)
     , _renderDelegateInterface(renderDelegateInterface)
     , _sPrim(val::undefined())
    {
      _sPrim = _renderDelegateInterface.call<val>("createSPrim", std::string("material"), id.GetAsString());
    }

    virtual ~Emscripten_Material() = default;

    virtual void Sync(HdSceneDelegate *sceneDelegate,
                      HdRenderParam   *renderParam,
                      HdDirtyBits     *dirtyBits) override
    {
      if (*dirtyBits == HdMaterial::Clean) {
        return;
      }
      runInMainThread([&]() {

        VtValue vtMat = sceneDelegate->GetMaterialResource(GetId());
        if (vtMat.IsHolding<HdMaterialNetworkMap>()) {
            HdMaterialNetworkMap const& hdNetworkMap =
                vtMat.UncheckedGet<HdMaterialNetworkMap>();

            for (auto& [networkId, network]: hdNetworkMap.map) {
                for (auto& node : network.nodes) {
                    val parameters = val::object();
                    for (auto &[parameterName, value] : node.parameters) {
                        // SdfAssetPath needs explicit conversion because the
                        // embind TypeID specialization may not be visible in
                        // all TUs that instantiate VtValue templates (ODR issue).
                        if (value.IsHolding<SdfAssetPath>()) {
                            const SdfAssetPath& assetPath = value.UncheckedGet<SdfAssetPath>();
                            // Use authored asset path — the JS TextureRegistry
                            // handles USDZ "0/" layer prefixes with its fallback
                            // mechanism. Resolved paths contain the full package
                            // path (e.g. //file.usdz[0/tex.png]) which would get
                            // double-bracketed by the JS resource path constructor.
                            const std::string& path = assetPath.GetAssetPath();
                            parameters.set(parameterName, val(path));
                        } else {
                            parameters.set(parameterName, value._GetJsVal());
                        }
                    }

                    _sPrim.call<val>("updateNode", networkId.GetString(), node.path.GetAsString(), parameters);
                }

                val relationships = val::array();
                int i = 0;
                for (auto &relationship : network.relationships) {
                    val relationshipObj = val::object();
                    relationshipObj.set("inputId", relationship.inputId.GetAsString());
                    relationshipObj.set("inputName", relationship.inputName);
                    relationshipObj.set("outputId", relationship.outputId.GetAsString());
                    relationshipObj.set("outputName", relationship.outputName);
                    relationships.set(i++, relationshipObj);
                }

                _sPrim.call<val>("updateFinished", networkId.GetString(), relationships);
            }
        }
        *dirtyBits = HdMaterial::Clean;
      });
    };

    virtual HdDirtyBits GetInitialDirtyBitsMask() const override {
        return HdMaterial::AllDirty;
    }

private:
    emscripten::val _renderDelegateInterface;
    emscripten::val _sPrim;


    Emscripten_Material()                                  = delete;
    Emscripten_Material(const Emscripten_Material &)             = delete;
    Emscripten_Material &operator =(const Emscripten_Material &) = delete;
};

const TfTokenVector WebRenderDelegate::SUPPORTED_RPRIM_TYPES =
{
    HdPrimTypeTokens->mesh,
    HdPrimTypeTokens->points
};

const TfTokenVector WebRenderDelegate::SUPPORTED_SPRIM_TYPES =
{
    HdPrimTypeTokens->material,
    HdPrimTypeTokens->extComputation  // Required for UsdSkel skinning computations
};

const TfTokenVector WebRenderDelegate::SUPPORTED_BPRIM_TYPES =
{
};

const TfTokenVector &
WebRenderDelegate::GetSupportedRprimTypes() const
{
    return SUPPORTED_RPRIM_TYPES;
}

const TfTokenVector &
WebRenderDelegate::GetSupportedSprimTypes() const
{
    return SUPPORTED_SPRIM_TYPES;
}

const TfTokenVector &
WebRenderDelegate::GetSupportedBprimTypes() const
{
    return SUPPORTED_BPRIM_TYPES;
}

HdRenderParam *
WebRenderDelegate::GetRenderParam() const
{
    return nullptr;
}

HdResourceRegistrySharedPtr
WebRenderDelegate::GetResourceRegistry() const
{
    static HdResourceRegistrySharedPtr resourceRegistry(new HdResourceRegistry);
    return resourceRegistry;
}

HdRenderPassSharedPtr
WebRenderDelegate::CreateRenderPass(HdRenderIndex *index,
                                HdRprimCollection const& collection)
{
    return HdRenderPassSharedPtr(
        new Hd_UnitTestNullRenderPass(index, collection));
}

HdInstancer *
WebRenderDelegate::CreateInstancer(HdSceneDelegate *delegate,
                                               SdfPath const& id)
{
    return new HdInstancer(delegate, id);
}

void
WebRenderDelegate::DestroyInstancer(HdInstancer *instancer)
{
    delete instancer;
}


HdRprim *
WebRenderDelegate::CreateRprim(TfToken const& typeId,
                                    SdfPath const& rprimId)
{
    // Skip skeleton debug visualization meshes
    // These are created by UsdSkelImagingSkeletonAdapter and have "Skeleton" as the prim name
    // We return a NullRprim that does nothing instead of nullptr to avoid Hydra tracking errors
    std::string pathStr = rprimId.GetAsString();
    if (pathStr.find("/Skeleton") != std::string::npos &&
        (pathStr.rfind("/Skeleton") == pathStr.length() - 9 ||
         pathStr.find("/Skeleton/") != std::string::npos)) {
        return new NullRprim(rprimId);
    }

    return new Emscripten_Rprim(typeId, rprimId, _renderDelegateInterface);
}

void
WebRenderDelegate::DestroyRprim(HdRprim *rPrim)
{
    delete rPrim;
}

HdSprim *
WebRenderDelegate::CreateSprim(TfToken const& typeId,
                                           SdfPath const& sprimId)
{
    if (typeId == HdPrimTypeTokens->material) {
        return new Emscripten_Material(sprimId, _renderDelegateInterface);
    } else if (typeId == HdPrimTypeTokens->extComputation) {
        // Return base extComputation for skeletal skinning support
        return new HdExtComputation(sprimId);
    } else {
        TF_CODING_ERROR("Unknown Sprim Type %s", typeId.GetText());
    }

    return nullptr;
}

HdSprim *
WebRenderDelegate::CreateFallbackSprim(TfToken const& typeId)
{
    if (typeId == HdPrimTypeTokens->material) {
        return new Emscripten_Material(SdfPath::EmptyPath(), _renderDelegateInterface);
    } else if (typeId == HdPrimTypeTokens->extComputation) {
        return new HdExtComputation(SdfPath::EmptyPath());
    } else {
        TF_CODING_ERROR("Unknown Sprim Type %s", typeId.GetText());
    }

    return nullptr;
}


void
WebRenderDelegate::DestroySprim(HdSprim *sPrim)
{
    delete sPrim;
}

HdBprim *
WebRenderDelegate::CreateBprim(TfToken const& typeId,
                                    SdfPath const& bprimId)
{
    TF_CODING_ERROR("Unknown Bprim Type %s", typeId.GetText());

    return nullptr;
}

HdBprim *
WebRenderDelegate::CreateFallbackBprim(TfToken const& typeId)
{
    TF_CODING_ERROR("Unknown Bprim Type %s", typeId.GetText());

    return nullptr;
}

void
WebRenderDelegate::DestroyBprim(HdBprim *bPrim)
{
    delete bPrim;
}

void
WebRenderDelegate::CommitResources(HdChangeTracker *tracker)
{
    _renderDelegateInterface.call<void>("CommitResources");
}

PXR_NAMESPACE_CLOSE_SCOPE
