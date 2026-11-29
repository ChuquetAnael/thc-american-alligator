"""Translated names of the added species, and where the game and the web pages look them up.

The game's localization table (pc10 #AD45D6C4) has 22 language columns in LOC_COLUMNS order. The web pages (launcher
lodge editor, kill page...) use the locale tables webroot/static.thehunter.com/static/built/js/locale/*.js
(hunterSetLocale({...}), loaded by JSONP without cache): one offline_<locale>.js per language, and the English one
under a hash name. Both need the key hun_species_<define>, or the name shows untranslated (2026-11-21: wolverine and
mandarin skull/trophy names in the launcher's lodge editor).
The IN-GAME lodge editor (key I) reads other tables, www.thehunterbeta.com/static/app/3.0.62/locale/<xx_yy>.js
(2026-11-28: it showed "[hun_species_t_rex]" and the wolverine / mandarin keys): add_web_names writes both sets.
usage (from a mod): from species_names import NAMES, add_web_names; add_web_names(webroot, 'wolverine', NAMES['wolverine'])
"""
import os, re

LOC_COLUMNS = ['en', 'de', 'es', 'et', 'fr', 'hr', 'hu', 'nl', 'pl', 'pt_BR', 'pt_PT', 'ru', 'sv', 'da', 'cs', 'nb',
               'it', 'fi', 'tr', 'sl', 'ka', 'ro']
NAMES = {
    'wolverine': ['Wolverine', 'Vielfraß', 'Glotón', 'Ahm', 'Glouton', 'Žderavac', 'Rozsomák', 'Veelvraat', 'Rosomak',
                  'Carcaju', 'Glutão', 'Росомаха', 'Järv', 'Jærv', 'Rosomák', 'Jerv', 'Ghiottone', 'Ahma',
                  'Kutup Porsuğu', 'Rosomah', 'Wolverine', 'Gluton'],
    'mandarin_duck': ['Mandarin Duck', 'Mandarinente', 'Pato mandarín', 'Mandariinpart', 'Canard mandarin',
                      'Mandarinka', 'Mandarinréce', 'Mandarijneend', 'Mandarynka', 'Pato-mandarim', 'Pato-mandarim',
                      'Мандаринка', 'Mandarinand', 'Mandarinand', 'Kachnička mandarinská', 'Mandarinand',
                      'Anatra mandarina', 'Mandariinisorsa', 'Mandarin Ördeği', 'Mandarinka', 'მანდარინი იხვი',
                      'Rață mandarin'],
    'american_alligator': ['American Alligator', 'Mississippi-Alligator', 'Aligátor americano', 'Mississippi alligaator',
              "Alligator d'Amérique", 'Američki aligator', 'Amerikai aligátor', 'Mississippi-alligator',
              'Aligator amerykański', 'Jacaré-americano', 'Aligátor-americano', 'Миссисипский аллигатор',
              'Amerikansk alligator', 'Amerikansk alligator', 'Aligátor severoamerický', 'Amerikansk alligator',
              'Alligatore americano', 'Mississippinalligaattori', 'Amerikan timsahı', 'Ameriški aligator',
              'ამერიკული ალიგატორი', 'Aligator american'],       # the American alligator (own id since 2026-11-28)
}
# web locale file per column ('en' = the hash-named English table)
WEB_FILES = {'en': 'edd2fb3960e3100957d13e8496352d47.js', 'de': 'offline_de_DE.js', 'es': 'offline_es_ES.js',
             'et': 'offline_et_EE.js', 'fr': 'offline_fr_FR.js', 'hr': 'offline_hr_HR.js', 'hu': 'offline_hu_HU.js',
             'nl': 'offline_nl_NL.js', 'pl': 'offline_pl_PL.js', 'pt_BR': 'offline_pt_BR.js',
             'pt_PT': 'offline_pt_PT.js', 'ru': 'offline_ru_RU.js', 'sv': 'offline_sv_SE.js', 'da': 'offline_da_DK.js',
             'cs': 'offline_cs_CZ.js', 'nb': 'offline_nb_NO.js', 'it': 'offline_it_IT.js', 'fi': 'offline_fi_FI.js',
             'tr': 'offline_tr_TR.js', 'sl': 'offline_sl_SI.js', 'ka': 'offline_ka_KA.js', 'ro': 'offline_ro_RO.js'}


def app_file(col):
    """In-game pages' locale file of a column: de -> de_de.js, pt_BR -> pt_br.js, en -> en_us.js."""
    if col == 'en':
        return 'en_us.js'
    return re.match(r'offline_(.*)\.js$', WEB_FILES[col]).group(1).lower() + '.js'


def web_tables(webroot):
    """(column, path) of every locale table of the web pages: the launcher's and the in-game ones."""
    launcher = os.path.join(webroot, 'static.thehunter.com', 'static', 'built', 'js', 'locale')
    ingame = os.path.join(webroot, 'www.thehunterbeta.com', 'static', 'app', '3.0.62', 'locale')
    return ([(col, os.path.join(launcher, WEB_FILES[col])) for col in LOC_COLUMNS]
            + [(col, os.path.join(ingame, app_file(col))) for col in LOC_COLUMNS])


def add_web_names(webroot, species, names):
    """Add or replace "hun_species_<species>" in every web locale table; returns the number of files changed."""
    key = f'hun_species_{species}'
    changed = 0
    by_column = dict(zip(LOC_COLUMNS, names))
    for col, path in web_tables(webroot):
        name = by_column[col]
        if not os.path.exists(path):          # another web version: nothing to do for this language
            continue
        text = open(path, encoding='utf-8', newline='').read()     # CRLF files: keep their line ends
        value = name.replace('\\', '\\\\').replace('"', '\\"')
        eol = '\r\n' if '\r\n' in text else '\n'
        line = f'"{key}": "{value}",{eol}'
        new = re.sub(r'^"' + re.escape(key) + r'": ".*",\r?\n', '', text, flags=re.M)
        m = re.search(r'^"hun_species_[a-z_]+": ".*",\r?\n', new, flags=re.M)
        assert m, f'no species key in {path}'
        new = new[:m.start()] + line + new[m.start():]
        if new != text:
            with open(path, 'w', encoding='utf-8', newline='') as f:
                f.write(new)
            changed += 1
    return changed


def remove_web_names(webroot, species):
    """Take "hun_species_<species>" out of every web locale table; returns the number of files changed."""
    key = f'hun_species_{species}'
    changed = 0
    for _, path in web_tables(webroot):
        if not os.path.exists(path):
            continue
        text = open(path, encoding='utf-8', newline='').read()
        new = re.sub(r'^"' + re.escape(key) + r'": ".*",\r?\n', '', text, flags=re.M)
        if new != text:
            with open(path, 'w', encoding='utf-8', newline='') as f:
                f.write(new)
            changed += 1
    return changed
