package ma.enset.nn.adapter;

import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.legacy.LegacyActivation;

/**
 * Adapter : expose une LegacyActivation sous le contrat ActivationFunction attendu par les neurones.
 */
public class LegacyActivationAdapter implements ActivationFunction {

    private final LegacyActivation legacyActivation;

    public LegacyActivationAdapter(LegacyActivation legacyActivation) {
        if (legacyActivation == null) {
            throw new IllegalArgumentException("L'ancienne fonction d'activation ne peut pas être nulle");
        }
        this.legacyActivation = legacyActivation;
    }

    @Override
    public double apply(double value) {
        return legacyActivation.calculer(value);
    }

    @Override
    public double derivative(double activatedValue) {
        return 1.0 - activatedValue * activatedValue;
    }

    @Override
    public String name() {
        return "LegacyTanh";
    }
}
