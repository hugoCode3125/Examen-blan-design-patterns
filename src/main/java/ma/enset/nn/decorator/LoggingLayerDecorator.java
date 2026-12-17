package ma.enset.nn.decorator;

import ma.enset.nn.layer.Layer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.Arrays;

/**
 * Décorateur concret : journalise chaque passage dans la couche et compte les appels.
 */
public class LoggingLayerDecorator extends LayerDecorator {

    private static final Logger log = LoggerFactory.getLogger(LoggingLayerDecorator.class);

    private int forwardCount;

    public LoggingLayerDecorator(Layer decorated) {
        super(decorated);
    }

    @Override
    public double[] forward(double[] input) {
        forwardCount++;
        log.debug("Couche '{}' appel n°{} : entrée={} ({})",
                name(), forwardCount, Arrays.toString(input), input.length);
        double[] output = super.forward(input);
        log.debug("Couche '{}' appel n°{} : sortie={} ({})",
                name(), forwardCount, Arrays.toString(output), output.length);
        return output;
    }

    public int getForwardCount() {
        return forwardCount;
    }
}
