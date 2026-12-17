package ma.enset.nn.config;

import ma.enset.nn.activation.IdentityActivation;
import ma.enset.nn.activation.SigmoidActivation;
import ma.enset.nn.activation.SoftmaxActivation;
import ma.enset.nn.core.LayerFactory;
import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.NeuralNetworkBuilder;
import ma.enset.nn.core.StandardLayerFactory;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/**
 * Déclare les composants du réseau comme beans Spring afin que les aspects AOP puissent les intercepter.
 * Architecture construite par le Builder : 3 neurones en entrée, 5 neurones cachés, 2 neurones en sortie.
 */
@Configuration
public class NeuralNetworkConfiguration {

    @Bean
    public LayerFactory layerFactory() {
        return new StandardLayerFactory();
    }

    @Bean
    public NeuralNetwork neuralNetwork(LayerFactory layerFactory,
                                       IdentityActivation identityActivation,
                                       SigmoidActivation sigmoidActivation,
                                       SoftmaxActivation softmaxActivation) {
        return new NeuralNetworkBuilder(layerFactory)
                .name("Reseau-3-5-2")
                .seed(42L)
                .inputLayer("Entree", 3, identityActivation)
                .hiddenLayer("Cachee", 5, sigmoidActivation)
                .outputLayer("Sortie", 2, softmaxActivation)
                .build();
    }
}
