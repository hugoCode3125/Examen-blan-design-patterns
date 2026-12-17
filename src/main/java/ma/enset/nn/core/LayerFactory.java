package ma.enset.nn.core;

import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.layer.Layer;

/**
 * Factory Method : crée les trois types de couches et leurs neurones.
 */
public interface LayerFactory {

    Layer createInputLayer(String name, int size, ActivationFunction activation);

    Layer createHiddenLayer(String name, int size, ActivationFunction activation);

    Layer createOutputLayer(String name, int size, ActivationFunction activation);
}
