package ma.enset.nn.activation;

import org.springframework.stereotype.Component;

/**
 * f(x) = 1 / (1 + exp(-x)).
 */
@Component
public class SigmoidActivation implements ActivationFunction {

    @Override
    public double apply(double value) {
        return 1.0 / (1.0 + Math.exp(-value));
    }

    @Override
    public double derivative(double activatedValue) {
        return activatedValue * (1.0 - activatedValue);
    }

    @Override
    public String name() {
        return "Sigmoid";
    }
}
