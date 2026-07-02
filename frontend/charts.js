(function (root) {
  const React = root.React;
  if (!React) return;

  const SVG_NS = 'http://www.w3.org/2000/svg';

  function createSvgElement(type, props, children) {
    return React.createElement(type, { ...props, xmlns: SVG_NS }, children);
  }

  function getNumericValue(item, dataKey) {
    const value = item && dataKey ? item[dataKey] : null;
    return Number(value) || 0;
  }

  function getSeriesData(data, dataKey) {
    return Array.isArray(data) ? data.map((item) => getNumericValue(item, dataKey)) : [];
  }

  function buildLinePath(values, width, height, pad) {
    if (!values.length) return '';
    const max = Math.max(...values, 1);
    const min = Math.min(...values, 0);
    const range = max - min || 1;
    const step = values.length === 1 ? 0 : (width - pad * 2) / (values.length - 1);

    return values.map((value, index) => {
      const x = pad + step * index;
      const y = height - pad - ((value - min) / range) * (height - pad * 2);
      return `${index === 0 ? 'M' : 'L'}${x.toFixed(2)},${y.toFixed(2)}`;
    }).join(' ');
  }

  function buildAreaPath(values, width, height, pad) {
    const linePath = buildLinePath(values, width, height, pad);
    if (!linePath) return '';
    const lastX = width - pad;
    const firstX = pad;
    const baseY = height - pad;
    return `${linePath} L ${lastX.toFixed(2)},${baseY.toFixed(2)} L ${firstX.toFixed(2)},${baseY.toFixed(2)} Z`;
  }

  function toPercent(value, total) {
    if (!total) return 0;
    return (value / total) * 100;
  }

  function polarToCartesian(cx, cy, radius, angleInDegrees) {
    const angleInRadians = (angleInDegrees - 90) * (Math.PI / 180.0);
    return {
      x: cx + radius * Math.cos(angleInRadians),
      y: cy + radius * Math.sin(angleInRadians)
    };
  }

  function describeArc(cx, cy, radius, startAngle, endAngle) {
    const start = polarToCartesian(cx, cy, radius, endAngle);
    const end = polarToCartesian(cx, cy, radius, startAngle);
    const largeArcFlag = endAngle - startAngle <= 180 ? '0' : '1';
    return [`M ${start.x} ${start.y}`, `A ${radius} ${radius} 0 ${largeArcFlag} 0 ${end.x} ${end.y}`, 'Z'].join(' ');
  }

  function ResponsiveContainer({ width = '100%', height = 180, children, style }) {
    return React.createElement(
      'div',
      { style: { width, height, position: 'relative', ...style } },
      React.createElement('div', { style: { width: '100%', height: '100%' } }, children)
    );
  }

  function AreaChart({ data = [], children }) {
    const values = getSeriesData(data, children?.props?.dataKey || 'value');
    const width = 100;
    const height = 100;
    const pad = 8;
    const linePath = buildLinePath(values, width, height, pad);
    const areaPath = buildAreaPath(values, width, height, pad);
    return React.createElement(
      'svg',
      { width: '100%', height: '100%', viewBox: '0 0 100 100', preserveAspectRatio: 'none', style: { display: 'block' } },
      React.createElement('rect', { x: 0, y: 0, width: 100, height: 100, fill: 'transparent' }),
      linePath ? React.createElement('path', { d: areaPath, fill: 'rgba(124, 134, 255, 0.18)' }) : null,
      linePath ? React.createElement('path', { d: linePath, fill: 'none', stroke: '#7c86ff', strokeWidth: '1.8' }) : null,
      children
    );
  }

  function BarChart({ data = [], children }) {
    const values = getSeriesData(data, children?.props?.dataKey || 'value');
    const width = 100;
    const height = 100;
    const pad = 8;
    const gap = 6;
    const max = Math.max(...values, 1);
    const barWidth = values.length > 1 ? (width - pad * 2 - gap * (values.length - 1)) / values.length : 20;

    return React.createElement(
      'svg',
      { width: '100%', height: '100%', viewBox: '0 0 100 100', preserveAspectRatio: 'none', style: { display: 'block' } },
      values.map((value, index) => {
        const barHeight = (value / max) * (height - pad * 2);
        const x = pad + index * (barWidth + gap);
        const y = height - pad - barHeight;
        return React.createElement('rect', { key: index, x, y, width: barWidth, height: barHeight, rx: 2, fill: '#7c86ff', opacity: 0.8 });
      }),
      children
    );
  }

  function LineChart({ data = [], children }) {
    const values = getSeriesData(data, children?.props?.dataKey || 'value');
    const width = 100;
    const height = 100;
    const pad = 8;
    const path = buildLinePath(values, width, height, pad);
    return React.createElement(
      'svg',
      { width: '100%', height: '100%', viewBox: '0 0 100 100', preserveAspectRatio: 'none', style: { display: 'block' } },
      path ? React.createElement('path', { d: path, fill: 'none', stroke: '#fc8181', strokeWidth: '1.6' }) : null,
      children
    );
  }

  function PieChart({ children }) {
    return React.createElement('svg', { width: '100%', height: '100%', viewBox: '0 0 100 100', preserveAspectRatio: 'none', style: { display: 'block' } }, children);
  }

  function Area() { return null; }
  function Bar() { return null; }
  function Line() { return null; }
  function XAxis() { return null; }
  function YAxis() { return null; }
  function Tooltip() { return null; }
  function Cell() { return null; }

  function Pie({ data = [], children, cx = '50%', cy = '50%', innerRadius = 30, outerRadius = 50, dataKey = 'value' }) {
    const total = data.reduce((sum, item) => sum + getNumericValue(item, dataKey), 0);
    const colors = React.Children.toArray(children).map((child) => child.props && child.props.fill).filter(Boolean);
    let startAngle = 0;

    return React.createElement(
      React.Fragment,
      null,
      data.map((item, index) => {
        const value = getNumericValue(item, dataKey);
        const angle = (value / total) * 360;
        const endAngle = startAngle + angle;
        const path = describeArc(50, 50, 50, startAngle, endAngle);
        startAngle = endAngle;
        return React.createElement('path', { key: index, d: path, fill: colors[index] || '#4a5568' });
      })
    );
  }

  function RadialBarChart({ children }) {
    return React.createElement('svg', { width: '100%', height: '100%', viewBox: '0 0 100 100', preserveAspectRatio: 'none', style: { display: 'block' } }, children);
  }

  function RadialBar() { return null; }

  const Recharts = {
    ResponsiveContainer,
    AreaChart,
    Area,
    BarChart,
    Bar,
    LineChart,
    Line,
    XAxis,
    YAxis,
    Tooltip,
    PieChart,
    Pie,
    Cell,
    RadialBarChart,
    RadialBar
  };

  root.Recharts = Recharts;
})(window);
