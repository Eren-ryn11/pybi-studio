/*
 * Mode Autopilote : la chorégraphie à l'écran (flèche, bulle, onde du clic).
 *
 * Injecté par vues/autopilote.py avec st.html, juste après assets/fleches.js (outils partagés avec
 * « Montre-moi » : retrouver un élément par son texte, dessiner et placer la flèche).
 * Python transmet window.pybiAuto.config :
 *     {cle, cible, type, bulle, geste, duree, ecoule, pause, exclure}   ou null (pas de flèche)
 *
 * IMPORTANT : ce script ne clique sur RIEN. Le clic est une animation ; le vrai changement (valeur
 * d'une liste, correction appliquée, modèle entraîné) est fait par Python, avec les actions de la liste
 * blanche, quand le temps du geste est écoulé.
 *
 * Le temps de l'animation vient de Python : « ecoule » = secondes déjà passées sur ce geste.
 * À chaque nouvelle « cle » (nouveau geste, ou étape rejouée), on note : départ = maintenant - ecoule.
 * Une relance de Streamlit qui renvoie la même clé ne change rien : l'animation continue sans sauter.
 *
 * Le geste en 3 temps, sur la durée « duree » :
 *   1. VISER     (0 à 0,9 s)        : la flèche glisse de sa place précédente jusqu'à l'élément. Le glissement
 *                                    est calculé ici à partir du temps du geste (pas une transition CSS) : la
 *                                    flèche suit l'élément même si la page défile, et la pause la fige net
 *   2. COMPRENDRE                   : la bulle affiche AUTOMATIQUEMENT le but de l'action
 *   3. CLIQUER   (dernier tiers)    : la bulle dit le geste (« Je choisis : X ») et une onde part de l'élément
 * Pause : le temps est figé ; la flèche et la bulle restent où elles sont.
 * Plan B : élément introuvable pendant 1,5 s, ou erreur JavaScript -> pas de flèche, petit message discret.
 * Python continue de toute façon : l'autopilote n'attend jamais le navigateur.
 */
(function () {
  window.pybiAuto = window.pybiAuto || {};
  window.pybiAuto.config = __CONFIG__;
  if (window.pybiAuto.boucle) {
    return; // la boucle tourne déjà : elle lit la nouvelle configuration au prochain tour
  }

  const outils = window.pybiFleches;
  const ANCRE = "pybi-auto-ancre"; // présente tant que le lecteur de l'autopilote est affiché
  const TAILLE = 46;
  const VISER = 0.9;               // secondes de glissement de la flèche
  const AVANT_PLAN_B = 1.5;        // secondes sans trouver l'élément avant le plan B

  const fleche = outils.creerFleche("pybi-fleche pybi-fleche-auto");
  const bulle = outils.creer("pybi-bulle pybi-bulle-auto");
  const discret = outils.creer("pybi-auto-discret");

  // État lisible depuis la console et par les tests du navigateur (Playwright)
  const etat = window.pybiAuto.etat = {cle: null, phase: null, trouve: false, planB: false, x: null, y: null,
                                        bulle: "", ondes: 0, cible: null, pause: false};
  let depart = 0, figeA = 0, cleVue = null, pauseVue = null, ondeFaite = false, defile = false, debutRecherche = 0;
  let origine = null;   // d'où part la flèche pour ce geste (sa position à la fin du geste précédent)
  let derniere = null;  // dernière position affichée

  function maintenant() {
    return performance.now() / 1000;
  }

  // Temps écoulé sur le geste, d'après Python (et figé pendant la pause)
  function tempsDuGeste(config) {
    const t = maintenant();
    if (config.cle !== cleVue || config.pause !== pauseVue) {
      // Nouveau geste, rejeu, pause ou reprise : on se recale sur le temps donné par Python
      if (config.cle !== cleVue) {
        ondeFaite = false;
        defile = false;
        debutRecherche = t;
        etat.planB = false;
        // première flèche : elle part du lecteur, en bas au centre de l'écran
        origine = derniere || {x: window.innerWidth / 2, y: window.innerHeight - 160};
      }
      cleVue = config.cle;
      pauseVue = config.pause;
      depart = t - config.ecoule;
      figeA = config.ecoule;
    }
    return config.pause ? figeA : t - depart;
  }

  function cacher() {
    fleche.style.display = "none";
    bulle.style.display = "none";
    etat.trouve = false;
    etat.phase = null;
  }

  function onde(element) {
    // Cercle qui s'agrandit et s'efface : l'animation du clic (CSS .pybi-onde)
    const r = element.getBoundingClientRect();
    const cercle = document.createElement("div");
    cercle.className = "pybi-onde";
    cercle.style.left = (r.left + r.width / 2) + "px";
    cercle.style.top = (r.top + r.height / 2) + "px";
    document.body.appendChild(cercle);
    setTimeout(() => cercle.remove(), 900);
    etat.ondes += 1;
  }

  function tour() {
    try {
      const config = window.pybiAuto.config;
      if (!config || !document.getElementById(ANCRE)) {
        cacher();
        discret.style.display = "none";
        cleVue = null;
        return;
      }
      const t = tempsDuGeste(config);
      etat.cle = config.cle;
      etat.pause = config.pause;
      fleche.classList.toggle("pybi-pause", config.pause);

      const trouve = outils.trouver(config.cible, config.exclure);
      if (!trouve) {
        cacher();
        if (maintenant() - debutRecherche >= AVANT_PLAN_B) {
          // PLAN B : on continue sans flèche, avec un message discret
          discret.textContent = "Je ne vois pas « " + config.cible.libelle + " » à l'écran : je continue sans flèche.";
          discret.style.display = "block";
          etat.planB = true;
        }
        return;
      }
      discret.style.display = "none";
      etat.planB = false;
      const element = trouve.element;
      if (!defile) {
        element.scrollIntoView({block: "center", behavior: "smooth"});
        defile = true;
      }

      // 1. VISER : de l'origine à l'élément, en douceur (lent au départ et à l'arrivée), puis collée à lui
      const p = outils.position(element.getBoundingClientRect(), TAILLE);
      const avance = Math.min(1, t / VISER);
      const douceur = avance * avance * (3 - 2 * avance);
      const x = origine.x + (p.x - origine.x) * douceur;
      const y = origine.y + (p.y - origine.y) * douceur;
      fleche.dataset.sens = p.sens;
      fleche.style.left = x + "px";
      fleche.style.top = y + "px";
      fleche.style.display = "block";
      derniere = {x: x, y: y};
      etat.trouve = true;
      etat.x = x;
      etat.y = y;
      etat.cible = element.getBoundingClientRect().toJSON();

      // 2. COMPRENDRE puis 3. CLIQUER
      const debutGeste = config.geste ? Math.max(VISER + 0.5, config.duree * 0.66) : config.duree + 1;
      let texte = "";
      if (t >= debutGeste) {
        etat.phase = "cliquer";
        texte = config.geste;
        if (!ondeFaite) {
          onde(element);
          ondeFaite = true;
        }
      } else if (t >= VISER) {
        etat.phase = "comprendre";
        texte = config.bulle;
      } else {
        etat.phase = "viser";
      }
      if (texte) {
        bulle.textContent = texte;
        bulle.style.display = "block";
        outils.placerBulle(bulle, x, y, TAILLE);
      } else {
        bulle.style.display = "none";
      }
      etat.bulle = texte;
    } catch (erreur) {
      // PLAN B : une erreur ne doit jamais gêner l'application ; Python continue sans la flèche
      cacher();
      etat.planB = true;
      console.warn("Autopilote PyBI Studio :", erreur);
    }
  }
  window.pybiAuto.boucle = setInterval(tour, 100);
})();
