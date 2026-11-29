"""American Alligator mission arc "Alligator Missions: Thaddeus' Ledger" (group 610, missions 6100-6109, Rougarou Bayou).

usage: python missions.py "<theHunter>\\server"          install (launcher, game and server closed)
       python missions.py "<theHunter>\\server" --undo   take the arc and its progress out
       add --jump N (testing) to mark missions 1 to N-1 done (no rewards) and make mission N the active one
Backups: <file>.before_alligator_missions next to each changed file (first run only).

Same places as the other arcs (mods/species_missions/missions.py): definitions in served/application_bootstrap.json, the
web client's cache in served/localstorage_dump.json, progress in profile/json_missions.json. The server checks the
objectives by parsing their sentences: every sentence below was run through its parser (server 1.0.2) and gives the
intended rule; change the wording only after checking again. A mission's "weapons" are every weapon with ethical ammo
for the alligator's species id (slot.py; the sentences restrict further). Kept apart from species_missions: that module ships in the release.
"""
import json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))
from lzstring_utf16 import compress_raw, decompress_raw
sys.path.insert(0, HERE)
import slot

ALLIGATOR = 'alligator'                              # stands for the species id (slot.species_id) in MISSIONS
FERAL_HOG, ROUGAROU = 5, 7                           # ROUGAROU: bootstrap reserve id (1-based)
GROUP = 610
IDS = [GROUP * 10 + i for i in range(10)]
FIRST_DEPENDENCIES = [0, 1, 2]                       # the tutorial missions, like every official arc
REWARDS = [100, 200, 300, 400, 600, 800, 1000, 1200, 1800, 3600]
TITLE, IMAGE = "Alligator Missions: Thaddeus' Ledger", 'hog'    # an existing mission picture (the swamp's hogs)
DESC = (
    "MilkaMax here. I was drying my socks in an old shack when I found a ledger under the floorboards. It belonged to "
    "One-armed Thaddeus, trapper, liar, and the last man to put a bullet in Old Absinthe, a gator so big the whole "
    "bayou whispers about him. Thaddeus wrote down how he meant to finish the job. He never got the chance. You have "
    "two arms. Interested?")

# (title, description, objectives, single expedition, species)
MISSIONS = [
    ('A Waterlogged Ledger',
     '"Page one: the beast knows where I sleep." Walk from the island to his old place and see what still crawls '
     'around it.',
     ["Start at L'île du Canard Noir.", "Then arrive at One-armed Thaddeus' Place in the same hunt.",
      'At any point during the same hunt, ID tracks from an American Alligator.'], True, [ALLIGATOR]),
    ('Pork for Bait',
     '"A gator won\'t come for a man he can smell. He will come for pork." Leave him a meal at Ella\'s Heart and look '
     'around.',
     ["Harvest a Feral Hog close to Ella's Heart (x -1767, y 8665).",
      'ID droppings from an American Alligator in the same hunt.', 'Spot an American Alligator in the same hunt.'],
     True, [FERAL_HOG, ALLIGATOR]),
    ('The Hand He Had Left',
     '"After that night I could only hold a revolver." Do it his way.',
     ['Harvest an American Alligator using a .45 Long Colt Revolver or a .454 Revolver.'], False, [ALLIGATOR]),
    ('Where the Skull Is Thin',
     '"His brain is no bigger than my thumb, and it is the only place that matters." Take him before he knows you are '
     'there.',
     ['Harvest an unspooked American Alligator with a brain shot.'], False, [ALLIGATOR]),
    ('The Blue Boat',
     '"Gunfire brings the warden. By Laurent\'s boat, you hunt quiet."',
     ["Harvest an American Alligator near the blue boat at Laurent's Rest (x -2717, y 9396) using a bow."], False,
     [ALLIGATOR]),
    ('Higher Ground',
     '"Never again with my feet in his kitchen." Thaddeus built a perch and swore he could reach across the bayou.',
     ['Harvest an American Alligator from a tripod stand from over 80 m (approx. 262 ft.).'], False, [ALLIGATOR]),
    ('Belly in the Mud',
     '"To beat him, lie like him." His grandfather\'s front-loader, one ball, chin in the mud.',
     ['Harvest an American Alligator while prone using a .50 Cap Lock Muzzleloader.'], False, [ALLIGATOR]),
    ('Teeth First',
     '"The day he runs at you, do not run. You will not like what happens if you run."',
     ['Harvest a charging American Alligator using a shotgun from under 15 m (approx. 49 ft.).'], False, [ALLIGATOR]),
    ('Two Before the Coffee Cools',
     '"His sons guard the channels. Take two quickly, or the second one is waiting for you."',
     ['Harvest two American Alligators within 30 minutes of each other.'], False, [ALLIGATOR]),
    ('Old Absinthe',
     'The last page is only a map: the Solitary End. "One cartridge. I only ever had one hand to load with."',
     ['Start at Whispering Woods Lodge.', 'Then arrive at The Solitary End (x -3900, y 10245) in the same hunt.',
      'At any point during the same hunt, harvest a male American Alligator with a score of at least 360 with a single '
      'shot using a .45-70 Buffalo Rifle.'], True, [ALLIGATOR]),
]


def weapons(boot, ethical):
    """Item ids of the weapons that fit an ammunition of the species' ethical list."""
    ethical = {int(a) for a in ethical}
    return sorted(i['id'] for i in boot['items']
                  if i.get('cat') == 1 and any(a['id'] in ethical for a in (i.get('fit') or {}).get('3', [])))


def build(boot, ethical, alligator):
    guns = weapons(boot, ethical)
    assert len(guns) > 50, f'only {len(guns)} weapons with ethical ammo'
    missions = []
    for i, (title, desc, objectives, single, species) in enumerate(MISSIONS):
        missions.append({
            'rewards': [{'text': f'{REWARDS[i]} gm$'}], 'title': title,
            'objectives': [{'id': k, 'title': t} for k, t in enumerate(objectives)],
            'singleplayer': False, 'species': [alligator if s == ALLIGATOR else s for s in species], 'weapons': guns, 'singleExpedition': single,
            'reserves': [ROUGAROU], 'dependencies': FIRST_DEPENDENCIES if i == 0 else [IDS[i - 1]],
            'id': IDS[i], 'desc': desc})
    group = {'missions': IDS, 'title': TITLE, 'image': IMAGE, 'id': GROUP, 'weapons': guns, 'reserves': [ROUGAROU],
             'hidden': False, 'species': [alligator], 'desc': DESC}
    return missions, group


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save(path, data):
    if not os.path.exists(path + '.before_alligator_missions'):
        shutil.copy2(path, path + '.before_alligator_missions')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f)


def jump(prof, number):
    """Testing: the missions before `number` (1-10) completed, `number` active, the later ones untouched."""
    for k in ('active', 'completed', 'available', 'favourites'):
        if isinstance(prof.get(k), list):
            prof[k] = [i for i in prof[k] if i not in IDS]
    prof['states'] = {key: v for key, v in prof['states'].items() if int(key) not in IDS}
    for i in IDS[:number - 1]:
        prof['completed'].append(i)
        prof['states'][str(i)] = {'state': 3, 'objectives': None}
    prof['active'].append(IDS[number - 1])
    prof['states'][str(IDS[number - 1])] = {'state': 2, 'objectives': []}


def main(server, undo, number=None):
    served = os.path.join(server, 'served')
    boot_path, ls_path = os.path.join(served, 'application_bootstrap.json'), os.path.join(served, 'localstorage_dump.json')
    boot, ls = load(boot_path), load(ls_path)
    titles = {m[0] for m in MISSIONS}
    clash = [m['id'] for m in boot['missions'] if m['id'] in IDS and m.get('title') not in titles]
    assert not clash, f'mission ids already used by other missions: {clash}'
    blob = load(os.path.join(served, 'connect_blob.fresh.json'))
    sid = None if undo else slot.species_id(os.path.dirname(os.path.abspath(server)))
    missions, group = ([], None) if undo else build(boot, blob['ethical'][sid], sid)
    boot['missions'] = [m for m in boot['missions'] if m['id'] not in IDS] + missions
    boot['mission_groups'] = [g for g in boot['mission_groups'] if g['id'] != GROUP] + ([group] if group else [])
    store = json.loads(ls['jStorage'])
    cached = [m for m in json.loads(decompress_raw(store['missions'])) if m['id'] not in IDS] + missions
    store['missions'] = compress_raw(json.dumps(cached, separators=(',', ':')))
    assert json.loads(decompress_raw(store['missions'])) == cached
    store['missionGroups'] = [g for g in store['missionGroups'] if g['id'] != GROUP] + ([group] if group else [])
    ls['jStorage'] = json.dumps(store, separators=(',', ':'))
    save(boot_path, boot)
    save(ls_path, ls)
    print(f'  application_bootstrap.json + localstorage_dump.json: {len(missions)} alligator missions'
          + (f', {len(group["weapons"])} weapons' if group else ''))

    prof_path = os.path.join(server, 'profile', 'json_missions.json')
    prof = load(prof_path)
    if undo:
        prof['active'] = [i for i in prof['active'] if i not in IDS]
        prof['completed'] = [i for i in prof['completed'] if i not in IDS]
        prof['states'] = {k: v for k, v in prof['states'].items() if int(k) not in IDS}
    elif IDS[0] not in prof['completed'] and str(IDS[0]) not in prof['states'] and IDS[0] not in prof['active']:
        prof['active'].append(IDS[0])
        prof['states'][str(IDS[0])] = {'state': 2, 'objectives': []}
    if number and not undo:
        jump(prof, number)
    save(prof_path, prof)
    print('  profile:', f'on mission {number}' if number and not undo else
          'first mission ' + ('removed' if undo else 'active'))


if __name__ == '__main__':
    main(sys.argv[1], '--undo' in sys.argv,
         int(sys.argv[sys.argv.index('--jump') + 1]) if '--jump' in sys.argv else None)
