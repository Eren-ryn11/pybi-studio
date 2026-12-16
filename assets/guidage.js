/*
 * Guidage « Montre-moi » : une flèche bleu néon désigne l'élément à utiliser.
 *
 * Ce script est injecté par vues/guide.py avec st.html, juste après assets/fleches.js (outils communs avec
 * l'autopilote : retrouver un élément par son texte, dessiner et placer la flèche). Il s'exécute directement dans la page
 * (pas d'iframe). Python lui transmet window.pybiGuidage.config :
 *     {cle: "3-1", etapes: [{cible: {genre, libelle, option?, retirer?}, explication, consigne, ecran}]}
 * ou null quand il n'y a rien à montrer.
 *
 * Le script ne décide PAS de la réussite d'une micro-étape : c'est Python qui la constate
 * (valeur d'un widget, événement du journal...) et renvoie une nouvelle configuration.
 * Seules les étapes « ecran » (onglet ouvert, panneau déplié), invisibles pour Python, sont sautées ici.
 *
 * Toutes les 300 ms, une boucle :
 *   1. lit la configuration (si le panneau du guide a disparu de la page, la flèche s'efface) ;
 *   2. saute les étapes « ecran » déjà faites ;
 *   3. retrouve l'élément par son TEXTE VISIBLE (libellé, texte du bouton, de l'onglet...) ;
 *   4. place la flèche à côté, et fait défiler la page jusqu'à lui (une fois par indication) ;
 *   5. s'il reste introuvable 3 secondes : PLAN B, un encadré affiche l'instruction écrite.
 * Une boucle (plutôt qu'un MutationObserver) suit aussi le défilement et les changements de taille,
 * et survit aux rechargements de Streamlit, qui remplacent les éléments de la page.
 */
(function () {
  window.pybiGuidage = window.pybiGuidage || {};
  window.pybiGuidage.config = __CONFIG__;
  if (window.pybiGuidage.boucle) {
    return; // la boucle tourne déjà : elle lira la nouvelle configuration au prochain tour
  }

  const ANCRE = "pybi-guidage-ancre"; // présente dans la page tant que le panneau du guide est affiché
  const TAILLE = 46;                  // taille de la flèche, en pixels
  const TOURS_AVANT_PLAN_B = 10;      // 10 tours de 300 ms = 3 secondes

  // Outils partagés avec l'autopilote (assets/fleches.js, placé avant ce script par Python)
  const outils = window.pybiFleches;
  const EXCLURE = ".st-key-panneau_guide"; // on ne désigne jamais un élément du panneau du guide

  // ---------- Les trois éléments affichés : flèche, bulle (au survol), encadré du plan B ----------
  const fleche = outils.creerFleche("pybi-fleche");
  const bulle = outils.creer("pybi-bulle");
  const planB = outils.creer("pybi-plan-b");
  let survol = false;
  fleche.addEventListener("mouseenter", () => { survol = true; });
  fleche.addEventListener("mouseleave", () => { survol = false; });

  // État lisible depuis la console (et par les tests du navigateur)
  const etat = window.pybiGuidage.etat = {cle: null, introuvable: 0, defile: false, trouve: false, planB: false};

  function trouver(cible) {
    return outils.trouver(cible, EXCLURE);
  }

  function faiteALecran(cible, element) {
    if (cible.genre === "onglet") {
      return element.getAttribute("aria-selected") === "true";
    }
    if (cible.genre === "deroulant") {
      const panneau = element.closest("details");
      return panneau ? panneau.open : element.getAttribute("aria-expanded") === "true";
    }
    return false;
  }

  // ---------- Affichage ----------
  function cacher() {
    window.pybiGuidage.element = null;
    fleche.style.display = "none";
    bulle.style.display = "none";
    etat.trouve = false;
  }
  function cacherTout() {
    cacher();
    planB.style.display = "none";
    etat.planB = false;
  }

  function placer(element, explication) {
    const p = outils.position(element.getBoundingClientRect(), TAILLE);
    fleche.dataset.sens = p.sens;
    fleche.style.left = p.x + "px";
    fleche.style.top = p.y + "px";
    fleche.style.display = "block";
    etat.trouve = true;

    // Bulle : seulement au survol de la flèche, sous elle (ou au-dessus s'il n'y a pas la place)
    bulle.textContent = explication;
    bulle.style.display = survol ? "block" : "none";
    if (survol) {
      outils.placerBulle(bulle, p.x, p.y, TAILLE);
    }
  }

  function montrerPlanB(etape) {
    cacher();
    planB.textContent = "";
    const titre = document.createElement("strong");
    titre.textContent = "Je ne trouve pas « " + etape.cible.libelle + " » à l'écran. ";
    planB.appendChild(titre);
    planB.appendChild(document.createTextNode(etape.consigne));
    planB.style.display = "block";
    etat.planB = true;
  }

  // ---------- La boucle ----------
  function tour() {
    try {
      const config = window.pybiGuidage.config;
      if (!config || !document.getElementById(ANCRE)) {
        cacherTout();
        return;
      }
      let choisie = null, trouve = null;
      for (const etape of config.etapes) {
        const resultat = trouver(etape.cible);
        if (etape.ecran && (!resultat || faiteALecran(etape.cible, resultat.element))) {
          continue; // déjà fait à l'écran (ou facultatif et absent) : on passe à la suite
        }
        choisie = etape;
        trouve = resultat;
        break;
      }
      if (!choisie) {
        cacherTout();
        return;
      }
      const cle = config.cle + "|" + choisie.cible.libelle;
      if (cle !== etat.cle) {          // nouvelle indication : on repart de zéro
        etat.cle = cle;
        etat.introuvable = 0;
        etat.defile = false;
      }
      if (!trouve) {
        etat.introuvable += 1;
        cacher();
        if (etat.introuvable >= TOURS_AVANT_PLAN_B) {
          montrerPlanB(choisie);
        }
        return;
      }
      planB.style.display = "none";
      etat.planB = false;
      window.pybiGuidage.element = trouve.element; // l'élément désigné (lisible depuis la console)
      if (!etat.defile) {
        trouve.element.scrollIntoView({block: "center", behavior: "smooth"});
        etat.defile = true;
      }
      placer(trouve.element, (choisie.explication + " " + (trouve.astuce || "")).trim());
    } catch (erreur) {
      // Le guidage ne doit jamais gêner l'application : on efface la flèche (le texte du guide reste)
      cacherTout();
      console.warn("Guidage PyBI Studio :", erreur);
    }
  }
  window.pybiGuidage.boucle = setInterval(tour, 300);
})();
