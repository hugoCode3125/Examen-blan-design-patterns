package ma.enset.nn.decorator;

import ma.enset.nn.layer.Layer;

/**
 * Décorateur concret : calcule des statistiques sur la dernière sortie de la couche.
 */
public class StatisticsLayerDecorator extends LayerDecorator {

    private int forwardCount;
    private double lastAverage;
    private double lastMin;
    private double lastMax;

    public StatisticsLayerDecorator(Layer decorated) {
        super(decorated);
    }

    @Override
    public double[] forward(double[] input) {
        double[] output = super.forward(input);
        forwardCount++;
        if (output.length == 0) {
            lastAverage = 0.0;
            lastMin = 0.0;
            lastMax = 0.0;
            return output;
        }
        double sum = 0.0;
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (double value : output) {
            sum += value;
            min = Math.min(min, value);
            max = Math.max(max, value);
        }
        lastAverage = sum / output.length;
        lastMin = min;
        lastMax = max;
        return output;
    }

    public int getForwardCount() {
        return forwardCount;
    }

    public double getLastAverage() {
        return lastAverage;
    }

    public double getLastMin() {
        return lastMin;
    }

    public double getLastMax() {
        return lastMax;
    }
}
