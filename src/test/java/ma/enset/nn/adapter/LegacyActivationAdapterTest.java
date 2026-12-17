package ma.enset.nn.adapter;

import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.legacy.LegacyTanhActivation;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LegacyActivationAdapterTest {

    private static final double EPSILON = 1e-9;

    @Test
    void adapterShouldTranslateApplyToLegacyCalculer() {
        ActivationFunction adapted = new LegacyActivationAdapter(new LegacyTanhActivation());

        assertEquals(Math.tanh(-1.0), adapted.apply(-1.0), EPSILON);
        assertEquals(Math.tanh(0.0), adapted.apply(0.0), EPSILON);
        assertEquals(Math.tanh(1.0), adapted.apply(1.0), EPSILON);
        assertEquals("LegacyTanh", adapted.name());
    }

    @Test
    void adapterShouldComputeTanhDerivativeFromActivatedValue() {
        ActivationFunction adapted = new LegacyActivationAdapter(new LegacyTanhActivation());

        double activated = adapted.apply(0.8);
        assertEquals(1.0 - Math.tanh(0.8) * Math.tanh(0.8), adapted.derivative(activated), EPSILON);
    }

    @Test
    void adapterShouldReuseLegacyInstance() {
        LegacyTanhActivation legacy = new LegacyTanhActivation();
        ActivationFunction adapted = new LegacyActivationAdapter(legacy);

        for (double value : new double[]{-2.0, -0.5, 0.5, 2.0}) {
            assertEquals(legacy.calculer(value), adapted.apply(value), EPSILON);
        }
    }

    @Test
    void adapterShouldRejectNullLegacyInstance() {
        assertThrows(IllegalArgumentException.class, () -> new LegacyActivationAdapter(null));
    }
}
