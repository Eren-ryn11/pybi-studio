"""
Vérification de l'autopilote DANS CHROME (la flèche est du JavaScript : AppTest ne l'exécute pas).

Lancer l'application, puis :
    streamlit run app.py --server.port 8599 --server.headless true
    python tests/verifier_autopilote_navigateur.py http://localhost:8599 dossier_des_captures
Nécessite Playwright (pip install playwright) et Google Chrome.

1) Lecture complète sur les 3 fichiers, un but différent chacun. Pendant chaque geste, on mesure la
   position de la flèche contre la boîte de l'élément visé ; après chaque « choisir », on lit la valeur
   affichée par la liste. Le premier fichier est joué avec les questions de compréhension.
2) Pause (flèche et bulle figées), retour par la barre (l'étape se rejoue depuis le geste 1)
3) Cas limites : élément introuvable, erreur JavaScript, petite fenêtre, rechargement pendant un geste
"""

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8599"
CAPTURES = Path(sys.argv[2] if len(sys.argv) > 2 else ".")
BUTS = [("ingenierie.xlsx", "savoir quels facteurs influencent la panne"),
        ("ventes.csv", "comparer le chiffre d'affaires selon la région"),
        ("etudiants.csv", "y a-t-il un lien entre les heures d'étude et la note de maths ?")]

# Ce que voit le navigateur à un instant donné : le geste, la flèche, l'élément visé, la bulle
MESURE = """() => {
  const a = window.pybiAuto;
  if (!a || !a.config || !window.pybiFleches) return null;
  const c = a.config, e = a.etat, f = document.querySelector('.pybi-fleche-auto');
  const t = window.pybiFleches.trouver(c.cible, c.exclure);
  const b = document.querySelector('.pybi-bulle-auto');
  return {cle: c.cle, type: c.type, libelle: c.cible.libelle, geste: c.geste, phase: e.phase, planB: e.planB,
          pause: c.pause, ondes: e.ondes, sens: f ? f.dataset.sens : null,
          fleche: f && f.style.display !== 'none' ? f.getBoundingClientRect().toJSON() : null,
          element: t ? t.element.getBoundingClientRect().toJSON() : null,
          bulle: b && b.style.display !== 'none' ? b.textContent : ''};
}"""

# Enregistreur installé DANS la page : toutes les 100 ms, il note pour chaque geste si la flèche a été vue,
# si sa pointe touchait l'élément, si la bulle s'est affichée seule, si l'onde du clic est partie ; et après
# chaque « choisir », si la liste affiche bien la valeur choisie. (Une boucle côté Python raterait des gestes.)
ENREGISTREUR = """() => {
  if (window.__enregistreur) { clearInterval(window.__enregistreur); }
  const gestes = window.__gestes = {};
  const valeurs = window.__valeurs = [];
  let attente = null, precedent = null;
  function valeur(libelle) {
    if (libelle === 'onglet') {   // l'onglet ouvert (aria-selected)
      const ouvert = [...document.querySelectorAll('[role=tab][aria-selected=true]')].map(o => window.pybiFleches.texte(o));
      return ouvert.join(' | ');
    }
    const l = [...document.querySelectorAll('[data-testid=stWidgetLabel]')]
      .find(x => window.pybiFleches.texte(x) === libelle && !x.closest('.st-key-autopilote_lecteur'));
    if (!l) return null;
    const bloc = l.closest('[data-testid=stElementContainer]');
    const coche = bloc.querySelector('input[type=radio]:checked');
    if (coche) return window.pybiFleches.texte(coche.closest('label'));
    const champ = bloc.querySelector('input');
    return champ ? champ.value : bloc.innerText;
  }
  function surLaCible(sens, f, e) {
    const mf = (f.top + f.bottom) / 2, me = (e.top + e.bottom) / 2, marge = Math.max(e.height / 2, 12) + 4;
    if (sens === 'droite') return e.left - f.right >= -4 && e.left - f.right <= 20 && Math.abs(mf - me) <= marge;
    if (sens === 'gauche') return f.left - e.right >= -4 && f.left - e.right <= 20 && Math.abs(mf - me) <= marge;
    return e.top - f.bottom >= -4 && e.top - f.bottom <= 20 && f.left >= e.left - 10 && f.left <= e.right;
  }
  window.__enregistreur = setInterval(() => {
    try {
      if (attente) {   // la valeur choisie au geste précédent est-elle affichée ?
        const lu = valeur(attente.libelle);
        if (lu && lu.includes(attente.attendu)) { valeurs.push([attente.libelle, attente.attendu, true, lu]); attente = null; }
        else if (performance.now() > attente.limite) { valeurs.push([attente.libelle, attente.attendu, false, lu || '']); attente = null; }
      }
      const a = window.pybiAuto;
      if (!a || !a.config) return;
      const c = a.config, e = a.etat;
      if (precedent && precedent.cle !== c.cle && precedent.type === 'choisir' && precedent.geste.startsWith('Je choisis : ')) {
        attente = {libelle: precedent.cible.libelle, attendu: precedent.geste.slice(13), limite: performance.now() + 4000};
      }
      if (precedent && precedent.cle !== c.cle && precedent.type === 'cliquer' && precedent.cible.genre === 'onglet') {
        attente = {libelle: 'onglet', attendu: precedent.cible.libelle, limite: performance.now() + 4000};
      }
      precedent = c;
      const g = gestes[c.cle] = gestes[c.cle] || {libelle: c.cible.libelle, type: c.type, vu: false, sur_cible: false,
                                                   bulle: false, onde: false, planB: false, ecarts: []};
      const f = document.querySelector('.pybi-fleche-auto');
      const visible = f && f.style.display !== 'none';
      g.vu = g.vu || visible;
      g.planB = g.planB || e.planB;
      g.onde = g.onde || e.phase === 'cliquer';
      if (visible && (e.phase === 'comprendre' || e.phase === 'cliquer')) {
        const t = window.pybiFleches.trouver(c.cible, c.exclure);
        if (t) {
          const fr = f.getBoundingClientRect(), er = t.element.getBoundingClientRect();
          const ok = surLaCible(f.dataset.sens, fr, er);
          g.sur_cible = g.sur_cible || ok;
          if (!ok && g.ecarts.length < 3) g.ecarts.push([f.dataset.sens, Math.round(fr.left), Math.round(fr.top), Math.round(er.left), Math.round(er.top), Math.round(er.width), Math.round(er.height)]);
        }
        const b = document.querySelector('.pybi-bulle-auto');
        g.bulle = g.bulle || (b && b.style.display !== 'none' && b.textContent.length > 0);
      }
    } catch (err) { console.warn('enregistreur', err); }
  }, 100);
}"""


def sur_la_cible(m) -> bool:
    """La pointe de la flèche touche-t-elle l'élément (à quelques pixels près) ?"""
    f, e = m["fleche"], m["element"]
    if not f or not e:
        return False
    milieu_f, milieu_e = (f["top"] + f["bottom"]) / 2, (e["top"] + e["bottom"]) / 2
    if m["sens"] == "droite":
        return -4 <= e["left"] - f["right"] <= 20 and abs(milieu_f - milieu_e) <= max(e["height"] / 2, 12) + 4
    if m["sens"] == "gauche":
        return -4 <= f["left"] - e["right"] <= 20 and abs(milieu_f - milieu_e) <= max(e["height"] / 2, 12) + 4
    return -4 <= e["top"] - f["bottom"] <= 20 and e["left"] - 10 <= f["left"] <= e["right"]


def bouton(page, nom, attente=1500):
    page.get_by_role("button", name=nom, exact=True).first.click()
    page.wait_for_timeout(attente)


def demarrer(page, fichier, but, vitesse="Rapide", questions=True):
    page.goto(URL)
    page.wait_for_timeout(3500)
    page.get_by_text("Mode Autopilote").click()
    page.wait_for_timeout(1500)
    bouton(page, fichier, 4000)
    page.get_by_label("Ton but").fill(but)
    page.get_by_label("Ton but").press("Control+Enter")
    page.wait_for_timeout(600)
    bouton(page, "Lancer l'autopilote", 4000)
    lecteur = page.locator(".st-key-autopilote_lecteur")
    lecteur.get_by_text(vitesse, exact=True).click()
    page.wait_for_timeout(800)
    if not questions:
        lecteur.get_by_text("Questions de compréhension").click()
        page.wait_for_timeout(800)


def repondre_question(page, captures: dict):
    zone = page.locator(".st-key-autopilote_question")
    if "question" not in captures:
        page.screenshot(path=str(CAPTURES / "nav_question.png"))
        captures["question"] = True
    zone.locator("label").nth(1).click()
    page.wait_for_timeout(400)
    bouton(page, "Valider ma réponse", 1500)
    if "avis" not in captures:
        page.screenshot(path=str(CAPTURES / "nav_avis.png"))
        captures["avis"] = True


def lecture_complete(page, fichier, but, questions):
    """Joue tout le scénario ; l'enregistreur de la page mesure chaque geste. Renvoie un bilan."""
    demarrer(page, fichier, but, questions=questions)
    page.evaluate(ENREGISTREUR)
    nb_questions, captures = 0, {}
    fin = time.time() + 480
    while time.time() < fin:
        if page.locator(".st-key-autopilote_question").count():
            nb_questions += 1
            repondre_question(page, captures)
            continue
        if page.get_by_role("button", name="Adopter ce résultat").count() and \
                page.get_by_role("button", name="Lecture", exact=True).count():
            break  # lecture finie : en pause à la dernière étape
        m = page.evaluate(MESURE)
        if m and m["libelle"] == "Opération" and m["phase"] == "comprendre" and "bulle" not in captures:
            page.screenshot(path=str(CAPTURES / f"nav_bulle_{fichier}.png"))
            captures["bulle"] = True
        if m and m["phase"] == "cliquer" and m["type"] == "choisir" and "clic" not in captures:
            page.screenshot(path=str(CAPTURES / f"nav_clic_{fichier}.png"))
            captures["clic"] = True
        page.wait_for_timeout(150)
    page.wait_for_timeout(1500)
    page.screenshot(path=str(CAPTURES / f"nav_fin_{fichier}.png"))
    return page.evaluate("() => window.__gestes"), page.evaluate("() => window.__valeurs"), nb_questions


def verifier_pause_et_retour(page):
    print("2) Pause et retour par la barre")
    demarrer(page, "ventes.csv", BUTS[1][1], vitesse="Normal", questions=False)
    # Attendre un geste en phase « comprendre » sur la page Préparation
    for _ in range(200):
        m = page.evaluate(MESURE)
        if m and m["libelle"] == "Opération" and m["phase"] == "comprendre":
            break
        page.wait_for_timeout(200)
    bouton(page, "Pause", 1200)
    avant = page.evaluate(MESURE)
    page.screenshot(path=str(CAPTURES / "nav_pause.png"))
    page.wait_for_timeout(6000)
    apres = page.evaluate(MESURE)
    fige = (avant["cle"] == apres["cle"] and avant["fleche"] == apres["fleche"] and avant["bulle"] == apres["bulle"]
            and avant["phase"] == apres["phase"] and apres["pause"])
    print(f"   {'✔' if fige else '✘'} pause : après 6 s, même geste ({apres['libelle']}), même position de flèche, "
          f"même bulle (« {apres['bulle'][:50]}… »)")
    bouton(page, "Lecture", 800)
    # Jouer jusqu'à l'étape 5, puis revenir à l'étape 3 par la barre (clic sur la piste)
    for _ in range(400):
        m = page.evaluate(MESURE)
        if m and m["cle"].split("-")[1] == "4":
            break
        page.wait_for_timeout(250)
    piste = page.locator(".st-key-autopilote_lecteur [role=group] > div").bounding_box()
    nb = 9  # étapes du scénario ventes (vérifié par tests/verifier_autopilote.py)
    page.mouse.click(piste["x"] + piste["width"] * 2 / (nb - 1), piste["y"] + piste["height"] / 2)
    page.wait_for_timeout(2500)
    m = page.evaluate(MESURE)
    titre = page.locator("h4", has_text="Étape").first.inner_text()
    historique = page.get_by_text("étape(s) de préparation").first.inner_text() if \
        page.get_by_text("étape(s) de préparation").count() else "aucune étape de préparation"
    rejoue = m is not None and m["cle"].split("-")[1:] == ["2", "0"]
    print(f"   {'✔' if rejoue else '✘'} barre → « {titre} » rejouée depuis le geste 1 (clé {m and m['cle']}), "
          f"barre latérale : {historique}")
    page.screenshot(path=str(CAPTURES / "nav_retour.png"))
    return fige and rejoue


def verifier_cas_limites(navigateur):
    print("3) Cas limites")
    page = navigateur.new_page(viewport={"width": 1440, "height": 1000})
    erreurs = []
    page.on("pageerror", lambda e: erreurs.append(str(e)))
    demarrer(page, "etudiants.csv", BUTS[2][1], vitesse="Lent", questions=False)
    page.wait_for_timeout(2000)
    # a) Élément introuvable : on change la cible côté navigateur
    # (une relance de Python peut réécrire la configuration juste après l'injection : on réessaie, 3 fois au plus)
    for _ in range(3):
        page.evaluate("() => { window.pybiAuto.config = Object.assign({}, window.pybiAuto.config, "
                      "{cible: {genre: 'bouton', libelle: 'Bouton qui n existe pas'}, cle: 'test-introuvable'}); }")
        page.wait_for_timeout(2500)
        etat = page.evaluate("() => window.pybiAuto.etat")
        discret = page.locator(".pybi-auto-discret").inner_text() if page.locator(".pybi-auto-discret").is_visible() else ""
        if etat["planB"] and discret:
            break
    page.screenshot(path=str(CAPTURES / "nav_plan_b.png"))
    geste_avant = page.locator("[data-testid=stCaptionContainer]", has_text="Geste").first.inner_text()
    page.wait_for_timeout(9000)
    geste_apres = page.locator("[data-testid=stCaptionContainer]", has_text="Geste").first.inner_text()
    print(f"   {'✔' if etat['planB'] and discret else '✘'} élément introuvable : pas de flèche, message discret "
          f"« {discret} » ; Python continue ({geste_avant[:30]}… → {geste_apres[:30]}…)")
    # b) Erreur JavaScript dans la recherche : pas de plantage
    page.evaluate("() => { window._trouver = window.pybiFleches.trouver; "
                  "window.pybiFleches.trouver = () => { throw new Error('panne simulée'); }; }")
    page.wait_for_timeout(1500)
    etat = page.evaluate("() => window.pybiAuto.etat")
    page.evaluate("() => { window.pybiFleches.trouver = window._trouver; }")
    page.wait_for_timeout(1500)
    retour = page.evaluate("() => window.pybiAuto.etat")
    print(f"   {'✔' if etat['planB'] and not etat['trouve'] else '✘'} erreur JavaScript simulée : flèche effacée "
          f"(plan B), puis {'flèche revenue' if retour['trouve'] else 'toujours sans flèche'} une fois réparé")
    # c) Petite fenêtre
    page.set_viewport_size({"width": 820, "height": 620})
    page.wait_for_timeout(3000)
    m = page.evaluate(MESURE)
    page.screenshot(path=str(CAPTURES / "nav_petite_fenetre.png"))
    print(f"   {'✔' if m and (m['fleche'] or m['planB']) else '✘'} petite fenêtre 820×620 : flèche "
          f"{'présente (' + m['sens'] + ')' if m and m['fleche'] else 'absente, plan B'}, "
          f"{'sur la cible' if m and sur_la_cible(m) else 'à vérifier sur la capture'}")
    page.set_viewport_size({"width": 1440, "height": 1000})
    # d) Rechargement pendant un geste : nouvelle session Streamlit, l'application repart proprement
    page.reload()
    page.wait_for_timeout(4000)
    exceptions = page.locator("[data-testid=stException]").count()
    lecteur = page.locator(".st-key-autopilote_lecteur").count()
    fleche = page.evaluate("() => !!document.querySelector('.pybi-fleche-auto') && "
                           "document.querySelector('.pybi-fleche-auto').style.display !== 'none'")
    print(f"   {'✔' if not exceptions and not lecteur and not fleche else '✘'} rechargement (F5) pendant un geste : "
          f"{exceptions} exception, lecteur {'présent' if lecteur else 'absent'}, flèche "
          f"{'visible' if fleche else 'absente'} (nouvelle session : l'autopilote est perdu, rien ne plante)")
    print(f"   erreurs JavaScript non rattrapées : {erreurs}")
    page.close()


if __name__ == "__main__":
    CAPTURES.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        navigateur = p.chromium.launch(channel="chrome")
        page = navigateur.new_page(viewport={"width": 1440, "height": 1000})
        erreurs = []
        page.on("pageerror", lambda e: erreurs.append(str(e)))
        print("1) Lecture complète sur les 3 fichiers")
        for numero, (fichier, but) in enumerate(BUTS):
            gestes, valeurs, nb_questions = lecture_complete(page, fichier, but, questions=numero == 0)
            gestes = {cle: g for cle, g in gestes.items() if not cle.startswith("test")}
            vus = [g for g in gestes.values() if g["vu"]]
            sur_cible = [g for g in vus if g["sur_cible"]]
            rates = [f"{g['libelle']} {g['ecarts'][:1]}" for g in vus if not g["sur_cible"]]
            plan_b = [g["libelle"] for g in gestes.values() if g["planB"]]
            ondes = sum(g["onde"] for g in gestes.values() if g["type"] != "regarder")
            cliquables = sum(g["type"] != "regarder" for g in gestes.values())
            print(f"   {fichier} : {len(gestes)} gestes, flèche affichée sur {len(vus)}, pointe sur l'élément pour "
                  f"{len(sur_cible)}/{len(vus)}{' (à côté : ' + ', '.join(rates) + ')' if rates else ''} ; "
                  f"bulle automatique sur {sum(g['bulle'] for g in vus)}/{len(vus)} ; onde du clic sur "
                  f"{ondes}/{cliquables} ; plan B : {plan_b or 'aucun'} ; questions : {nb_questions}")
            for libelle, attendu, ok, lu in valeurs:
                print(f"      {'✔' if ok else '✘'} {libelle} → « {attendu} » {'affiché' if ok else 'NON affiché (lu : ' + lu + ')'}")
            print(f"      exceptions Streamlit : {page.locator('[data-testid=stException]').count()}")
        verifier_pause_et_retour(page)
        print(f"   erreurs JavaScript non rattrapées : {erreurs}")
        page.close()
        verifier_cas_limites(navigateur)
        navigateur.close()
