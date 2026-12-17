package ma.enset.nn.activation;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ActivationFunctionsTest {

    private static final double EPSILON = 1e-9;

    @Test
    void sigmoidShouldComputeLogisticFunctionAndDerivative() {
        SigmoidActivation sigmoid = new SigmoidActivation();

        assertEquals(0.5, sigmoid.apply(0.0), EPSILON);
        assertEquals(1.0 / (1.0 + Math.exp(-2.0)), sigmoid.apply(2.0), EPSILON);
        assertEquals(0.25, sigmoid.derivative(0.5), EPSILON);
        assertEquals("Sigmoid", sigmoid.name());
        assertEquals(false, sigmoid.isVectorWise());
    }

    @Test
    void defaultApplyVectorShouldMapEachScalarValue() {
        ActivationFunction sigmoid = new SigmoidActivation();

        double[] result = sigmoid.applyVector(new double[]{-1.0, 0.0, 1.0});

        assertEquals(3, result.length);
        assertEquals(sigmoid.apply(-1.0), result[0], EPSILON);
        assertEquals(0.5, result[1], EPSILON);
        assertEquals(sigmoid.apply(1.0), result[2], EPSILON);
    }

    @Test
    void identityShouldReturnValueAndDerivativeOne() {
        IdentityActivation identity = new IdentityActivation();

        assertEquals(-3.5, identity.apply(-3.5), EPSILON);
        assertEquals(1.0, identity.derivative(42.0), EPSILON);
        assertEquals("Identity", identity.name());
        assertEquals(false, identity.isVectorWise());
    }

    @Test
    void softmaxShouldProduceProbabilityDistributionOverVector() {
        SoftmaxActivation softmax = new SoftmaxActivation();

        double[] output = softmax.applyVector(new double[]{1.0, 2.0, 3.0});

        double sum = 0.0;
        for (double value : output) {
            sum += value;
        }
        double denominator = Math.exp(1.0) + Math.exp(2.0) + Math.exp(3.0);
        assertEquals(1.0, sum, EPSILON);
        assertEquals(Math.exp(1.0) / denominator, output[0], EPSILON);
        assertEquals(Math.exp(2.0) / denominator, output[1], EPSILON);
        assertEquals(Math.exp(3.0) / denominator, output[2], EPSILON);
        assertEquals("Softmax", softmax.name());
        assertTrue(softmax.isVectorWise());
    }

    @Test
    void softmaxShouldBeInvariantByTranslationAndStableForLargeValues() {
        SoftmaxActivation softmax = new SoftmaxActivation();

        double[] first = softmax.applyVector(new double[]{1.0, 2.0, 3.0});
        double[] shifted = softmax.applyVector(new double[]{1001.0, 1002.0, 1003.0});
        double[] large = softmax.applyVector(new double[]{1000.0, 1001.0, 1002.0});

        for (int i = 0; i < first.length; i++) {
            assertEquals(first[i], shifted[i], 1e-9);
            assertEquals(first[i], large[i], 1e-9);
        }
    }

    @Test
    void softmaxShouldRejectScalarUsage() {
        SoftmaxActivation softmax = new SoftmaxActivation();

        assertThrows(UnsupportedOperationException.class, () -> softmax.apply(0.5));
        assertThrows(UnsupportedOperationException.class, () -> softmax.derivative(0.5));
    }
}
