package ma.enset.nn.core;

/**
 * Exemple étiqueté : vecteur d'entrée et vecteur cible pour l'apprentissage.
 */
public record TrainingSample(double[] input, double[] target) {
}
