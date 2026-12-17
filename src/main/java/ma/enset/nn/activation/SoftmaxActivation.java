package ma.enset.nn.activation;

import org.springframework.stereotype.Component;

/**
 * Softmax appliquée à un vecteur : sortie_i = exp(x_i) / somme(exp(x_j)).
 * Réservée aux couches dont tous les neurones partagent cette fonction.
 */
@Component
public class SoftmaxActivation implements ActivationFunction {

    @Override
    public double apply(double value) {
        throw new UnsupportedOperationException(
                "Softmax s'applique à un vecteur de valeurs, pas à une valeur scalaire");
    }

    @Override
    public boolean isVectorWise() {
        return true;
    }

    @Override
    public double[] applyVector(double[] values) {
        double max = Double.NEGATIVE_INFINITY;
        for (double value : values) {
            max = Math.max(max, value);
        }
        double[] exponentials = new double[values.length];
        double sum = 0.0;
        for (int i = 0; i < values.length; i++) {
            exponentials[i] = Math.exp(values[i] - max);
            sum += exponentials[i];
        }
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = exponentials[i] / sum;
        }
        return result;
    }

    @Override
    public double derivative(double activatedValue) {
        throw new UnsupportedOperationException(
                "La dérivée de Softmax n'est pas scalaire ; la rétropropagation utilise sortie - cible");
    }

    @Override
    public String name() {
        return "Softmax";
    }
}
