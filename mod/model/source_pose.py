"""Ground truth for the retargeting: the source model skinned by its OWN skeleton at a time of one of its animations
(glTF linear blend skinning), written as a static .rbm in our frame for tools/render_rbm.py --block-textures.

usage: python -I source_pose.py <scene.gltf> <animation index> <time s> <out.rbm>
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
sys.path.insert(0, HERE)
import gltf_read, rbm_write
import from_wildmesh as F

if __name__ == '__main__':
    path, anim, t, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    m = gltf_read.load(path)
    rest = gltf_read.world_at(m, None, 0.0)
    W = gltf_read.world_at(m, anim, t)
    jn = m['joint_nodes']
    Ginv = np.eye(4)            # glTF: the skinned mesh node's own transform is ignored (joint world x inverse bind)
    skin_m = [Ginv @ W[jn[j]] @ np.linalg.inv(m['bind'][j]) for j in range(len(jn))]
    blocks = []
    for prim, img in zip(m['prims'], m['images']):
        p = np.c_[prim['pos'], np.ones(len(prim['pos']))]
        res = np.zeros((len(p), 3))
        for k in range(4):
            mats = np.stack([skin_m[j] for j in prim['joints'][:, k]])
            res += prim['weights'][:, k:k + 1] * np.einsum('nij,nj->ni', mats, p)[:, :3]
        xyz = F.conv(res)
        n = len(xyz)
        blocks.append(dict(xyz=xyz, uv=prim['uv'], faces=prim['tri'], weights=np.c_[np.ones(n), np.zeros((n, 3))],
                           local=np.zeros((n, 4), int), palette=[1], textures=[os.path.basename(img)]))
    open(out, 'wb').write(rbm_write.build_blocks(F.TEMPLATE, blocks))
    print(out)
