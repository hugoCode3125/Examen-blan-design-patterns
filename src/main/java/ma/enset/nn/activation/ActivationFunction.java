package ma.enset.nn.activation;

/**
 * Stratégie de fonction d'activation utilisée par un neurone.
 */
public interface ActivationFunction {

    double apply(double value);

    default double[] applyVector(double[] values) {
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = apply(values[i]);
        }
        return result;
    }

    default boolean isVectorWise() {
        return false;
    }

    /**
     * Dérivée exprimée en fonction de la sortie déjà activée.
     */
    default double derivative(double activatedValue) {
        return 1.0;
    }

    String name();
}
