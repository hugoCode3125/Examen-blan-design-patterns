package ma.enset.nn.legacy;

/**
 * Ancienne implémentation disponible dans le système existant : tangente hyperbolique.
 */
public class LegacyTanhActivation implements LegacyActivation {

    @Override
    public double calculer(double valeur) {
        return Math.tanh(valeur);
    }
}
