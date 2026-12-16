/*
 * Outils communs aux flèches de PyBI Studio, partagés par :
 *   - assets/guidage.js   (« Montre-moi » du guide : l'utilisateur fait lui-même)
 *   - assets/autopilote.js (Mode Autopilote : l'application fait sous ses yeux)
 *
 * Ce fichier est placé AVANT chacun de ces scripts quand Python les injecte (st.html).
 * Il définit window.pybiFleches une seule fois :
 *   trouver(cible, exclure) : retrouve un élément de la page par son TEXTE VISIBLE
 *   creerFleche(classe)     : crée la flèche (dessin SVG fait avec l'API du DOM)
 *   creer(classe)           : crée un élément vide (bulle, encadré...) caché, ajouté à la page
 *   position(rect, taille)  : où placer la flèche à côté d'un élément, et dans quel sens
 *
 * Attention : jamais de signe « inférieur à » collé à une lettre ou à une barre oblique dans ce fichier :
 * le filtre de sécurité de Streamlit (DOMPurify) supprimerait tout le script.
 */
window.pybiFleches = window.pybiFleches || (function () {
  const SVG = "http://www.w3.org/2000/svg";

  function creer(classe) {
    const element = document.createElement("div");
    element.className = classe;
    element.style.display = "none";
    document.body.appendChild(element);
    return element;
  }

  function creerFleche(classe) {
    const fleche = creer(classe);
    const dessin = document.createElementNS(SVG, "svg");
    dessin.setAttribute("viewBox", "0 0 48 48");
    dessin.setAttribute("width", "46");
    dessin.setAttribute("height", "46");
    dessin.setAttribute("aria-hidden", "true");
    const trace = document.createElementNS(SVG, "path");
    trace.setAttribute("d", "M4 19h24V7l17 17-17 17V29H4z");
    trace.setAttribute("fill", "currentColor");
    dessin.appendChild(trace);
    fleche.appendChild(dessin);
    return fleche;
  }

  // ---------- Retrouver un élément par son texte ----------
  function texte(element) {
    // Texte visible, sans les noms des icônes (« check » d'un bouton, « speed » d'un onglet...)
    // ni les espaces en trop. Les icônes Material sont marquées translate="no" par Streamlit.
    const copie = element.cloneNode(true);
    copie.querySelectorAll('[data-testid="stIconMaterial"], [data-testid="stExpanderIcon"], [translate="no"]')
      .forEach((icone) => icone.remove());
    return copie.textContent.replace(/\s+/g, " ").trim();
  }
  function commencePar(t, attendu) {
    // « Région (8 vide(s)) », « Région · Catégorie » ou « Région — incohérences » correspondent à « Région »
    return t === attendu || [" (", " ·", " —"].some((suite) => t.startsWith(attendu + suite));
  }
  function visible(element) {
    const r = element.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  }
  function chercher(selecteur, zone, test, exclure) {
    // Le plus court des textes qui conviennent (le plus précis), hors des zones exclues (panneaux)
    const trouves = Array.from(zone.querySelectorAll(selecteur))
      .filter((e) => !(exclure && e.closest(exclure)) && visible(e) && test(texte(e)));
    trouves.sort((a, b) => texte(a).length - texte(b).length);
    return trouves[0] || null;
  }
  function listeOuverte(bloc) {
    // Le champ d'une liste déroulante (rôle « combobox ») indique s'il est ouvert
    return bloc.querySelector('[role="combobox"][aria-expanded="true"]') !== null;
  }
  function montrerDansLaListe(option) {
    // La liste ouverte a sa propre barre de défilement : on la fait défiler (elle seule) jusqu'à l'option
    const liste = option.closest('[role="listbox"]');
    if (!liste) {
      return;
    }
    const zone = liste.getBoundingClientRect(), r = option.getBoundingClientRect();
    if (r.top < zone.top || r.bottom > zone.bottom) {
      option.scrollIntoView({block: "nearest"});
    }
  }

  /*
   * cible : {genre, libelle, option?, retirer?}. Genres : page (lien du menu), onglet, deroulant, bouton,
   * titre (texte à lire), liste (selectbox / multiselect), choix (bouton radio), texte (champ de saisie).
   * Renvoie {element, astuce} ou null si l'élément n'est pas (encore) à l'écran.
   */
  function trouver(cible, exclure) {
    const page = document.querySelector('[data-testid="stMain"]') || document.body;
    const libelle = cible.libelle;
    if (cible.genre === "page") {
      const lien = chercher('[data-testid="stSidebarNavLink"]', document, (t) => t === libelle, exclure);
      return lien && {element: lien};
    }
    if (cible.genre === "onglet") {
      const onglet = chercher('[role="tab"]', page, (t) => t === libelle, exclure);
      return onglet && {element: onglet};
    }
    if (cible.genre === "deroulant") {
      const titre = chercher('[data-testid="stExpander"] summary', page, (t) => commencePar(t, libelle), exclure);
      return titre && {element: titre};
    }
    if (cible.genre === "bouton") {
      const bouton = chercher("button", page, (t) => t === libelle, exclure);
      return bouton && {element: bouton};
    }
    if (cible.genre === "titre") {
      const titre = chercher('h1, h2, h3, h4, h5, h6, [data-testid="stMetricLabel"], [data-testid="stWidgetLabel"], ' +
                             '[data-testid="stExpander"] summary', page, (t) => commencePar(t, libelle), exclure);
      return titre && {element: titre};
    }

    // Widgets (liste, choix, texte) : on part de leur étiquette, puis on descend dans le widget
    const etiquette = chercher('[data-testid="stWidgetLabel"]', page, (t) => t === libelle, exclure);
    if (!etiquette) {
      return null;
    }
    const bloc = etiquette.closest('[data-testid="stElementContainer"]') || etiquette.parentElement;
    if (cible.genre === "choix") {
      const option = Array.from(bloc.querySelectorAll("label")).find((l) => texte(l) === cible.option);
      return {element: option || bloc.querySelector('[role="radiogroup"]') || bloc};
    }
    if (cible.genre === "texte") {
      return {element: bloc.querySelector("input, textarea") || bloc};
    }
    // Liste déroulante : la flèche montre le champ, puis l'option quand la liste est ouverte
    const saisie = bloc.querySelector('[role="combobox"]');
    const champ = (saisie && saisie.closest('[role="group"]')) || bloc;
    if (cible.retirer) {
      // Liste à choix multiples : chaque valeur choisie est une étiquette avec une petite croix
      const etiquetteValeur = Array.from(bloc.querySelectorAll("[data-tag]"))
        .find((tag) => visible(tag) && tag.getAttribute("aria-label") === cible.retirer);
      if (etiquetteValeur) {
        return {element: etiquetteValeur.querySelector("button") || etiquetteValeur,
                astuce: "Clique sur cette petite croix pour retirer « " + cible.retirer + " »."};
      }
    }
    if (cible.option && listeOuverte(bloc)) {
      const option = chercher('[role="option"]', document, (t) => commencePar(t, cible.option), exclure);
      if (option) {
        montrerDansLaListe(option);
        return {element: option, astuce: "Clique sur cette option."};
      }
      return {element: champ, astuce: "Tape « " + cible.option + " » pour la trouver dans la liste."};
    }
    return {element: champ, astuce: cible.option ? "Ouvre la liste : je te montrerai l'option à choisir." : ""};
  }

  // ---------- Où placer la flèche ----------
  function position(r, taille) {
    if (r.left >= taille + 10) {                              // à gauche de l'élément, pointe vers la droite
      return {sens: "droite", x: r.left - taille - 6, y: r.top + r.height / 2 - taille / 2};
    }
    if (r.right + taille + 10 <= window.innerWidth) {         // sinon à droite, pointe vers la gauche
      return {sens: "gauche", x: r.right + 6, y: r.top + r.height / 2 - taille / 2};
    }
    return {sens: "bas", x: r.left + 12, y: r.top - taille - 6}; // sinon au-dessus, pointe vers le bas
  }

  // Place une bulle sous un point (ou au-dessus s'il n'y a pas la place), sans sortir de l'écran
  function placerBulle(bulle, x, y, taille) {
    const largeur = bulle.offsetWidth, hauteur = bulle.offsetHeight;
    bulle.style.left = Math.max(8, Math.min(x - 20, window.innerWidth - largeur - 8)) + "px";
    const dessous = y + taille + 8;
    bulle.style.top = (dessous + hauteur > window.innerHeight ? Math.max(8, y - hauteur - 8) : dessous) + "px";
  }

  return {creer, creerFleche, texte, commencePar, visible, trouver, position, placerBulle};
})();
