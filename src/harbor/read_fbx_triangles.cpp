// Read-only Assimp bridge. The caller converts FBX axes and units to UE metres.
#include <assimp/Importer.hpp>
#include <assimp/config.h>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <cstdint>
#include <iostream>
#include <string>

void write_triangles(const aiScene& scene, const aiNode& node, const aiMatrix4x4& parent) {
    const aiMatrix4x4 transform = parent * node.mTransformation;
    const std::string name = node.mName.C_Str();
    if (name.rfind("UCX_", 0) == 0 || name.rfind("UBX_", 0) == 0 ||
        name.rfind("USP_", 0) == 0 || name.rfind("UCP_", 0) == 0) {
        return;
    }
    for (unsigned i = 0; i < node.mNumMeshes; ++i) {
        const aiMesh& mesh = *scene.mMeshes[node.mMeshes[i]];
        for (unsigned j = 0; j < mesh.mNumFaces; ++j) {
            const aiFace& face = mesh.mFaces[j];
            if (face.mNumIndices != 3) {
                continue;
            }
            const bool reflected = transform.Determinant() < 0;
            for (unsigned k = 0; k < 3; ++k) {
                const unsigned index = reflected && k > 0 ? 3 - k : k;
                const aiVector3D point = transform * mesh.mVertices[face.mIndices[index]];
                const float xyz[] = {point.x, point.y, point.z};
                std::cout.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
            }
        }
    }
    for (unsigned i = 0; i < node.mNumChildren; ++i) {
        write_triangles(scene, *node.mChildren[i], transform);
    }
}

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    Assimp::Importer importer;
    importer.SetPropertyBool(AI_CONFIG_IMPORT_FBX_READ_MATERIALS, false);
    importer.SetPropertyBool(AI_CONFIG_IMPORT_FBX_READ_TEXTURES, false);
    const aiScene* scene = importer.ReadFile(argv[1], aiProcess_Triangulate);
    if (!scene || !scene->mMetaData) {
        std::cerr << importer.GetErrorString() << '\n';
        return 1;
    }
    for (const char* key : {"UpAxis", "UpAxisSign", "FrontAxis", "FrontAxisSign", "CoordAxis", "CoordAxisSign"}) {
        int32_t value = 99;
        scene->mMetaData->Get(key, value);
        std::cout << value << ' ';
    }
    float units = 0;
    scene->mMetaData->Get("UnitScaleFactor", units);
    std::cout << units << '\n';
    write_triangles(*scene, *scene->mRootNode, aiMatrix4x4{});
}
