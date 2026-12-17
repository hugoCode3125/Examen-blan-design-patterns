package ma.enset.nn.activation;

import org.springframework.stereotype.Component;

/**
 * f(x) = x.
 */
@Component
public class IdentityActivation implements ActivationFunction {

    @Override
    public double apply(double value) {
        return value;
    }

    @Override
    public double derivative(double activatedValue) {
        return 1.0;
    }

    @Override
    public String name() {
        return "Identity";
    }
}
