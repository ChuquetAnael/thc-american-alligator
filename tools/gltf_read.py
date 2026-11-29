"""Read a skinned glTF 2.0 model (.gltf + .bin; downloaded files are data: run python with -I).

load(path) -> dict with
    'joints': names (skin order), 'parents' (index in the joint list or -1), 'bind' (4x4 world matrices of the joints in
              the bind pose = inverse of the inverse bind matrices),
    'mesh_node': the node carrying the skinned mesh (its own transform is IGNORED by glTF skinning: joint matrix =
              joint world x inverse bind matrix, vertices land in the world frame),
    'prims':  list of dicts (mesh name, material index, 'pos' (n,3), 'nrm', 'uv' (n,2), 'tri' (m,3), 'joints' (n,4),
              'weights' (n,4)), positions in the skin's bind space,
    'images': image file per material (base colour), 'animations': names.
usage: python -I gltf_read.py scene.gltf      (prints the bounding box and the main joints' bind positions)
"""
import json, os, struct, sys
import numpy as np

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def load(path):
    g = json.load(open(path, encoding='utf-8'))
    base = os.path.dirname(os.path.abspath(path))
    bufs = [open(os.path.join(base, b['uri']), 'rb').read() for b in g['buffers']]

    def acc(i):
        a = g['accessors'][i]
        bv = g['bufferViews'][a['bufferView']]
        dt, nc = COMP[a['componentType']], NCOMP[a['type']]
        off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        stride = bv.get('byteStride', 0)
        item = np.dtype(dt).itemsize * nc
        raw = bufs[bv['buffer']]
        if stride and stride != item:
            out = np.stack([np.frombuffer(raw, dt, nc, off + k * stride) for k in range(a['count'])])
        else:
            out = np.frombuffer(raw, dt, a['count'] * nc, off).reshape(a['count'], nc)
        if a.get('normalized') and dt in (np.uint8, np.uint16):
            out = out.astype(np.float32) / np.iinfo(dt).max
        return out

    skin = g['skins'][0]
    jnodes = skin['joints']
    ibm = acc(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1)     # column-major in the file
    bind = np.linalg.inv(ibm)
    parent_node = {}
    for ni, n in enumerate(g['nodes']):
        for c in n.get('children', []):
            parent_node[c] = ni
    index = {n: i for i, n in enumerate(jnodes)}
    parents = [index.get(parent_node.get(n), -1) for n in jnodes]
    names = [g['nodes'][n].get('name', f'node{n}') for n in jnodes]
    prims = []
    for m in g['meshes']:
        for p in m['primitives']:
            at = p['attributes']
            prims.append(dict(name=m.get('name'), material=p.get('material'),
                              pos=acc(at['POSITION']).astype(np.float64), nrm=acc(at['NORMAL']).astype(np.float64),
                              uv=acc(at['TEXCOORD_0']).astype(np.float64), tri=acc(p['indices']).reshape(-1, 3).astype(np.int64),
                              joints=acc(at['JOINTS_0']).astype(np.int64), weights=acc(at['WEIGHTS_0']).astype(np.float64)))
    images = []
    for mat in g['materials']:
        ext = mat.get('extensions', {}).get('KHR_materials_pbrSpecularGlossiness', {})
        tex = ext.get('diffuseTexture') or mat.get('pbrMetallicRoughness', {}).get('baseColorTexture')
        img = g['images'][g['textures'][tex['index']]['source']]['uri'] if tex else None
        images.append(os.path.join(base, img) if img else None)
    anims = []
    for a in g.get('animations', []):
        ch = []
        for c in a['channels']:
            smp = a['samplers'][c['sampler']]
            ch.append((c['target']['node'], c['target']['path'], acc(smp['input'])[:, 0].astype(np.float64),
                       acc(smp['output']).astype(np.float64)))
        anims.append(dict(name=a.get('name'), channels=ch, duration=max(c[2][-1] for c in ch)))
    node_parent = [parent_node.get(i, -1) for i in range(len(g['nodes']))]
    mesh_node = next(i for i, n in enumerate(g['nodes']) if 'skin' in n and 'mesh' in n)
    return dict(joints=names, parents=parents, bind=bind, prims=prims, images=images, joint_nodes=jnodes, mesh_node=mesh_node,
                nodes=g['nodes'], node_parent=node_parent, anims=anims,
                animations=[a.get('name') for a in g.get('animations', [])])


def _qslerp(a, b, t):
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + (b - a) * t
    else:
        th = np.arccos(d)
        q = (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)
    return q / np.linalg.norm(q)


def _qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def world_at(model, anim, t):
    """4x4 world matrix of every node at time t of animation `anim` (index); LINEAR sampling."""
    local = []
    for n in model['nodes']:
        if 'matrix' in n:
            local.append(np.array(n['matrix']).reshape(4, 4).T)
            continue
        local.append([np.array(n.get('translation', [0, 0, 0]), float), np.array(n.get('rotation', [0, 0, 0, 1]), float),
                      np.array(n.get('scale', [1, 1, 1]), float)])
    for node, path, times, vals in (model['anims'][anim]['channels'] if anim is not None else []):
        if isinstance(local[node], np.ndarray):
            continue
        k = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 1))
        k2 = min(k + 1, len(times) - 1)
        u = 0.0 if k2 == k or times[k2] == times[k] else float(np.clip((t - times[k]) / (times[k2] - times[k]), 0, 1))
        idx = {'translation': 0, 'rotation': 1, 'scale': 2}.get(path)
        if idx is None:
            continue
        a, b = vals[k], vals[k2]
        local[node][idx] = _qslerp(a, b, u) if idx == 1 else a + (b - a) * u
    mats = []
    for l in local:
        if isinstance(l, np.ndarray):
            mats.append(l)
            continue
        m = np.eye(4)
        m[:3, :3] = _qmat(l[1]) * l[2][None, :]
        m[:3, 3] = l[0]
        mats.append(m)
    world = [None] * len(mats)

    def w(i):
        if world[i] is None:
            p = model['node_parent'][i]
            world[i] = mats[i] if p < 0 else w(p) @ mats[i]
        return world[i]
    return [w(i) for i in range(len(mats))]


if __name__ == '__main__':
    d = load(sys.argv[1])
    allp = np.concatenate([p['pos'] for p in d['prims']])
    print('bbox', allp.min(0).round(3), allp.max(0).round(3))
    for i, n in enumerate(d['joints']):
        if '_end' not in n and not n.startswith('f'):
            print(f'{i:4d} {n:28s} parent {d["parents"][i]:4d}  bind pos {d["bind"][i][:3, 3].round(3)}')
